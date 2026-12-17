"""Packaged catalog, coordinator, replay, and export for the penalized score."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch17.latency_penalized_episode_score"
_EVIDENCE = (
    "admissible|10000,8000,9000,6000,7000|"
    "30000000,16000000,18000000,6000000,14000000|"
    "0.5|0.05|395000000000|500000000000|0.79"
)


def _request(action_id: str, reference: int = 5000) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "final_success": True,
            "mandatory_constraints_met": True,
            "quality_bps": {
                "plan": 8000,
                "retrieval": 9000,
                "tool": 6000,
                "consistency": 7000,
            },
            "weights_bps": {
                "success": 3000,
                "plan": 2000,
                "retrieval": 2000,
                "tool": 1000,
                "consistency": 2000,
                "latency": 1000,
            },
            "total_latency_ms": 2500,
            "latency_ref_ms": reference,
        },
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r17_penalized_discovery_and_a_bad_reference_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter17 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_17")
    assert chapter17.experiment_ids[4] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("zero-reference", 0))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.penalized_handler.calls == 0
    assert application.success_handler.calls == 0
    assert application.consistency_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r17_penalized_score_replays_and_exports_the_finite_score() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "status").value == 1
    assert _scalar(primary, "quality_sum").value == 0.84
    assert _scalar(primary, "normalized_penalty").value == 0.5
    assert _scalar(primary, "weighted_penalty").value == 0.05
    assert _scalar(primary, "numerator").value == 395_000_000_000
    assert _scalar(primary, "denominator").value == 500_000_000_000
    assert _scalar(primary, "diagnostic_score").value == 0.79
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert [row[0].value for row in outputs["qualities"].table.rows] == [
        10000,
        8000,
        9000,
        6000,
        7000,
    ]
    assert [row[0].value for row in outputs["terms"].table.rows] == [
        30000000,
        16000000,
        18000000,
        6000000,
        14000000,
    ]
    assert application.penalized_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.penalized_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "latency_penalized_episode_score"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(411, 412), (412, 413)]
    assert [ref.section_label for ref in provenance.source_refs] == ["C17-A08", "C17-M06"]
    assert provenance.source_refs[0].code_ids == ("Code 17.1.py",)
    text = " ".join(provenance.limitations)
    assert "C17-A08" in text and "411" in text and "C17-M06" in text and "413" in text
    assert "supplementary" in text
    assert "Status is admissible." in text
    assert "Score is 0.79." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch17.latency_penalized_episode_score_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/penalized-score.json")
    assert "0.79" in exported
    assert application.penalized_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-penalized-score.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.penalized_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


def _export(application: object, run_id: str, key: str) -> str:
    artifact = application.coordinator.export_run("session-a", run_id, key)  # type: ignore[attr-defined]
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(text))
    assert exported.provenance is not None
    assert _finite(text)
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
