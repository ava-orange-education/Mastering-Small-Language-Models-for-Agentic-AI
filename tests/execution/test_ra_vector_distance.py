"""Packaged catalog, coordinator, replay, and export for vector geometry."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appa.vector_distance_and_angle"
_EVIDENCE = (
    "24|25|25|2|5.0|5.0|1.4142135623730951|0.96|"
    "0.040000000000000036|0.283794109208328"
)


def _request(action_id: str, u: list[int], v: list[int]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"u": u, "v": v},
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    return {item.output_id: item for item in result.outputs}[output_id].scalar


def test_ra_vector_discovery_and_a_bad_coordinate_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_A")
    assert appendix.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", [3, 4], [4, 101]))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.vector_handler.calls == 0
    assert application.sets_handler.calls == 0
    assert application.mapping_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_vector_replay_keeps_finite_zero_distinct_from_unavailable() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", [3, 4], [4, 3]))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "dot_product").value == 24
    assert _scalar(primary, "distance_squared").value == 2
    assert _scalar(primary, "distance").value == math.sqrt(2)
    cosine = {item.output_id: item for item in primary.result.outputs}["cosine"]
    assert cosine.table.rows[0][0].value == 0.96
    assert application.vector_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", [3, 4], [4, 3]))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.vector_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "vector_distance_and_angle"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(452, 455), (452, 455)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AA-M09", "AA-M10"]
    text = " ".join(provenance.limitations)
    assert "AA-M09" in text and "AA-M10" in text and "452" in text and "455" in text
    assert "supplementary" in text and "1e-12" in text
    assert "Dot product is 24." in text and "Cosine is 0.96." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appa.vector_distance_and_angle_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/vector-distance.json")
    assert _finite(exported)
    assert '"state":"unavailable"' not in exported
    same = application.coordinator.submit("session-a", _request("same", [3, 4], [3, 4]))
    same_text = _export(application, same.run_id, "exports/session-a/identical-vectors.json")
    same_angle = _output(same_text, "angle_radians")
    assert same_angle.table.rows[0][0].state == "finite"
    assert same_angle.table.rows[0][0].value == 0.0
    assert '"state":"unavailable"' not in same_text
    zero = application.coordinator.submit("session-a", _request("zero", [0, 0], [3, 4]))
    zero_text = _export(application, zero.run_id, "exports/session-a/zero-vector.json")
    zero_angle = _output(zero_text, "angle_radians")
    zero_norm = _output(zero_text, "norm_u")
    assert zero_norm.scalar is not None and zero_norm.scalar.state == "finite"
    assert zero_norm.scalar.value == 0.0
    assert zero_angle.table.rows[0][0].state == "unavailable"
    assert zero_angle.table.rows[0][0].reason_code == "zero_vector"
    assert '"state":"unavailable"' in zero_text and "zero_vector" in zero_text
    assert application.vector_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-vector.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.vector_handler.calls == 3
    assert application.sets_handler.calls == 0
    assert application.runtime.acquire_count == 3  # type: ignore[attr-defined]


def _export(application: object, run_id: str, key: str) -> str:
    artifact = application.coordinator.export_run("session-a", run_id, key)  # type: ignore[attr-defined]
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(text))
    assert exported.provenance is not None
    return text


def _output(text: str, output_id: str) -> object:
    exported = ExportEnvelope.model_validate(json.loads(text))
    return next(item for item in exported.results.outputs if item.output_id == output_id)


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
