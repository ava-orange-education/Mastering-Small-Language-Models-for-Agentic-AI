"""Packaged catalog, coordinator, replay, and export for finite mappings."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appa.finite_mapping_properties"
_EVIDENCE = "2|2|2|1|1|1|1|1|1|x,a;y,b|a:1;b:1|x:1;y:1|x,y|a,x;b,y"


def _request(action_id: str, domain: list[str], codomain: list[str], pairs: list[dict[str, str]]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "domain_ids": domain,
            "codomain_ids": codomain,
            "pairs": pairs,
        },
    )


def _reference(action_id: str) -> RunRequest:
    return _request(
        action_id,
        ["a", "b"],
        ["x", "y"],
        [
            {"domain_id": "a", "codomain_id": "x"},
            {"domain_id": "b", "codomain_id": "y"},
            {"domain_id": "b", "codomain_id": "y"},
        ],
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    return {item.output_id: item for item in result.outputs}[output_id].scalar


def test_ra_mapping_discovery_and_a_bad_row_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_A")
    assert appendix.experiment_ids[0] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("bad", ["a", "a"], ["x"], []),
    )
    assert rejected.state == "rejected" and rejected.result is None
    assert application.mapping_handler.calls == 0
    assert application.hardware_handler.calls == 0
    assert application.proxy_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_mapping_replays_and_keeps_empty_and_absent_inverses_distinct() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _reference("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "pair_count").value == 2
    assert _scalar(primary, "is_function").value == 1
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert outputs["bijective"].table.rows[0][0].value == 1
    assert outputs["inverse_count"].table.rows[0][0].value == 2
    assert application.mapping_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _reference("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.mapping_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "finite_mapping_properties"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(447, 452), (447, 452), (448, 451)]
    assert [ref.section_label for ref in provenance.source_refs] == [
        "AA-M05",
        "AA-M06",
        "Figures A.2-A.5",
    ]
    text = " ".join(provenance.limitations)
    assert "AA-M05" in text and "AA-M06" in text and "447" in text and "452" in text
    assert "448" in text and "451" in text and "Figure" in text and "supplementary" in text
    assert "Inverse is x,a;y,b." in text
    assert "Injective is 1, surjective is 1, and bijective is 1." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appa.finite_mapping_properties_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/finite-mapping.json")
    assert _finite(exported)
    assert '"state":"unavailable"' not in exported
    missing = application.coordinator.submit(
        "session-a",
        _request("missing", ["a", "b"], ["x"], [{"domain_id": "a", "codomain_id": "x"}]),
    )
    assert missing.state == "succeeded" and missing.result is not None
    unavailable = _export(application, missing.run_id, "exports/session-a/missing-mapping.json")
    assert '"state":"unavailable"' in unavailable
    assert "not_a_function" in unavailable
    assert "not_a_bijection" in unavailable
    assert application.mapping_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-mapping.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.mapping_handler.calls == 2
    assert application.hardware_handler.calls == 0
    assert application.proxy_handler.calls == 0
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
