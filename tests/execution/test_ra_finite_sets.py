"""Packaged catalog, coordinator, replay, and export for finite sets."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appa.finite_set_operations"
_MAPPING = "appa.finite_mapping_properties"
_EVIDENCE = (
    "5|3|3|5|1|2|2|2|2|9|1,2,3,4,5|3|1,2|4,5|4,5|1,2|"
    "1,3;1,4;1,5;2,3;2,4;2,5;3,3;3,4;3,5|0|0|0|0|0"
)


def _request(action_id: str, universe: list[int], left: list[int], right: list[int]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "universe_values": universe,
            "left_values": left,
            "right_values": right,
        },
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    return {item.output_id: item for item in result.outputs}[output_id].scalar


def test_ra_sets_discovery_and_a_bad_member_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_A")
    assert appendix.experiment_ids[0] == _MAPPING
    assert appendix.experiment_ids[1] == _EXPERIMENT
    mapping = next(item for item in discovered if item.experiment_id == _MAPPING)
    attribution = [
        (ref.section_label, ref.printed_pages.start, ref.printed_pages.end, ref.source_revision)
        for ref in mapping.source_refs
    ]
    assert attribution == [
        ("AA-M05", 447, 452, "V15"),
        ("AA-M06", 447, 452, "V15"),
        ("Figures A.2-A.5", 448, 451, "V15"),
    ]
    assert all(ref.implementation_class == "supplementary" for ref in mapping.source_refs)
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", [1, 1], [1], [1]))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.sets_handler.calls == 0
    assert application.mapping_handler.calls == 0
    assert application.hardware_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_sets_replay_and_export_keep_empty_collections_present() -> None:
    application = compose()
    primary = application.coordinator.submit(
        "session-a",
        _request("primary", [1, 2, 3, 4, 5], [1, 2, 3], [3, 4, 5]),
    )
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "union_count").value == 5
    assert _scalar(primary, "intersection_count").value == 1
    assert _scalar(primary, "product_count").value == 9
    assert _scalar(primary, "union_count").value == 3 + 3 - 1
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert [row[0].value for row in outputs["union"].table.rows] == [1, 2, 3, 4, 5]
    product_rows = [tuple(cell.value for cell in row) for row in outputs["product"].table.rows]
    assert product_rows[0] == (1, 3)
    assert product_rows[-1] == (3, 5)
    assert application.sets_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit(
        "session-a",
        _request("primary", [1, 2, 3, 4, 5], [1, 2, 3], [3, 4, 5]),
    )
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.sets_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "finite_set_operations"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(443, 447), (443, 447), (443, 447)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AA-M02", "AA-M03", "AA-M04"]
    text = " ".join(provenance.limitations)
    assert "AA-M02" in text and "AA-M03" in text and "AA-M04" in text
    assert "443" in text and "447" in text and "supplementary" in text
    assert "Union cardinality is 5." in text
    assert "Product cardinality is 9." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appa.finite_set_operations_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/finite-sets.json")
    assert _finite(exported)
    empty = application.coordinator.submit("session-a", _request("empty", [], [], []))
    assert empty.state == "succeeded" and empty.result is not None
    body = _export(application, empty.run_id, "exports/session-a/empty-sets.json")
    assert '"rows":[]' in body and '"total_count":0' in body
    assert '"state":"unavailable"' not in body
    assert application.sets_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-sets.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.sets_handler.calls == 2
    assert application.mapping_handler.calls == 0
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]


def _export(application: object, run_id: str, key: str) -> str:
    artifact = application.coordinator.export_run("session-a", run_id, key)  # type: ignore[attr-defined]
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(text))
    assert exported.provenance is not None
    return text


def _finite(text: str) -> bool:
    def walk(value: object) -> bool:
        if isinstance(value, float):
            return math.isfinite(value)
        if isinstance(value, dict):
            return all(walk(item) for item in value.values())
        if isinstance(value, list):
            return all(walk(item) for item in value)
        return True

    return walk(json.loads(text))
