"""Packaged catalog, coordinator, replay, and export for the linear map."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appb.linear_map_basis_and_probes"
_WEIGHTS = [[2, -1], [0, 3], [4, 1]]
_INPUTS = [[1, 2, 3], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
_EVIDENCE = (
    "4x3|3x2|4x2|2,-1;0,3;4,1|2,0,4;-1,3,1|"
    "14,8;0,3;2,-1;4,1|14,8;0,3;2,-1;4,1|1"
)


def _request(
    action_id: str,
    inputs: list[list[int]],
    weights: list[list[int]],
) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"inputs": inputs, "weights": weights},
    )


def _values(run: object, output_id: str) -> list[int]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    return [row[-1].value for row in table.rows]


def test_ra_linear_discovery_and_a_bad_matrix_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_B")
    assert appendix.experiment_ids[0] == "appb.rectangular_matrix_product"
    assert appendix.experiment_ids[1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", [[1, 2]], [[101]]))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.linear_handler.calls == 0
    assert application.matrix_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_linear_replay_exports_both_constructions() -> None:
    application = compose()
    inputs = [list(row) for row in _INPUTS]
    weights = [list(row) for row in _WEIGHTS]
    primary = application.coordinator.submit("session-a", _request("primary", inputs, weights))
    assert inputs == _INPUTS and weights == _WEIGHTS
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _values(primary, "basis_output") == [14, 8, 0, 3, 2, -1, 4, 1]
    assert _values(primary, "probe_output") == [14, 8, 0, 3, 2, -1, 4, 1]
    assert _values(primary, "basis_images") == [2, -1, 0, 3, 4, 1]
    assert _values(primary, "probes") == [2, 0, 4, -1, 3, 1]
    agreement = {item.output_id: item for item in primary.result.outputs}["agreement"].scalar
    assert agreement is not None and agreement.state == "finite" and agreement.value == 1
    assert application.linear_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", inputs, weights))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.linear_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "linear_map_basis_and_probes"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(473, 476), (477, 479)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AB-M03", "AB-M06"]
    text = " ".join(provenance.limitations)
    assert "AB-M03" in text and "473" in text and "476" in text and "474" in text
    assert "AB-M06" in text and "477" in text and "479" in text and "AB-E02" in text
    assert "supplementary" in text and "finite bounds" in text
    assert "Basis output is 14,8;0,3;2,-1;4,1." in text
    assert "Probe output is 14,8;0,3;2,-1;4,1." in text
    assert "The constructions agree." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appb.linear_map_basis_and_probes_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/linear-map.json")
    assert _finite(exported)
    assert '"state":"unavailable"' not in exported
    assert application.linear_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-linear-map.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.linear_handler.calls == 1
    assert application.matrix_handler.calls == 0
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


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
