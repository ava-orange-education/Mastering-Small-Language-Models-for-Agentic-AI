"""Packaged catalog, coordinator, replay, and export for planar rotation."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest
from utm_lab.estimates.planar_rotation_equivalence import agrees

_EXPERIMENT = "appa.planar_rotation_equivalence"
_HALF = math.sqrt(2) / 2
_EVIDENCE = (
    "90|0.7071067811865476|0.7071067811865476|6.123233995736766e-17|-1.0|1.0|"
    "6.123233995736766e-17|-0.7071067811865476|0.7071067811865476|"
    "-0.7071067811865476|0.7071067811865476|1.0|1.0|"
    "0.7071067811865476|0.7071067811865476"
)


def _request(action_id: str, vector: list[float], angle: int) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"vector": vector, "angle_deg": angle},
    )


def _value(run: object, output_id: str) -> float:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    assert type(scalar.value) is float
    return scalar.value


def test_ra_rotation_discovery_and_a_bad_angle_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_A")
    assert appendix.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", [1.0, 0.0], 361))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.rotation_handler.calls == 0
    assert application.vector_handler.calls == 0
    assert application.sets_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_rotation_replay_exports_both_finite_paths() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", [_HALF, _HALF], 90))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert agrees(_value(primary, "matrix_x"), -_HALF)
    assert agrees(_value(primary, "matrix_y"), _HALF)
    assert agrees(_value(primary, "complex_x"), -_HALF)
    assert agrees(_value(primary, "complex_y"), _HALF)
    assert agrees(_value(primary, "input_norm"), 1.0)
    assert agrees(_value(primary, "output_norm"), 1.0)
    assert application.rotation_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", [_HALF, _HALF], 90))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.rotation_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "planar_rotation_equivalence"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(455, 461), (455, 461), (455, 461), (463, 464)]
    assert [ref.section_label for ref in provenance.source_refs] == [
        "AA-M12",
        "AA-M13",
        "AA-M14",
        "solved exercise 7",
    ]
    text = " ".join(provenance.limitations)
    assert "AA-M12" in text and "AA-M14" in text and "455" in text and "461" in text
    assert "463" in text and "464" in text and "supplementary" in text and "1e-12" in text
    assert "Signed angle is 90." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appa.planar_rotation_equivalence_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/planar-rotation.json")
    assert _finite(exported)
    assert '"state":"unavailable"' not in exported
    assert "NaN" not in exported and "Infinity" not in exported
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-rotation.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.rotation_handler.calls == 1
    assert application.vector_handler.calls == 0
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
