"""Packaged catalog, coordinator, replay, and export for canary simulation."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch13.canary_promotion_simulation"
_STAGES = (
    "validate_data",
    "test_code",
    "evaluate_model",
    "build_artifact",
    "validate_final_build",
    "authorize_canary",
    "deploy_canary",
    "verify_canary",
)
_BASE = "base-1"
_CAND = "cand-1"


def _request(
    action_id: str,
    count: int = 8,
    failed: str = "",
    ready: bool = False,
    **overrides: object,
) -> RunRequest:
    rows = [
        {
            "stage": stage,
            "build_id": _CAND,
            "passed": stage != failed,
        }
        for stage in _STAGES[:count]
    ]
    values: dict[str, object] = {
        "baseline_id": _BASE,
        "candidate_id": _CAND,
        "baseline_rollback_ready": ready,
        "evidence": rows,
    }
    values.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def _value(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar.value


def test_r13_canary_discovery_and_a_bad_prefix_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter13 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_13")
    assert chapter13.experiment_ids[5] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    skipped = _request(
        "skipped",
        evidence=[
            {"stage": "validate_data", "build_id": _CAND, "passed": True},
            {"stage": "evaluate_model", "build_id": _CAND, "passed": True},
        ],
    )
    extra = _request("extra", note=1)
    same = _request("same", baseline_id=_CAND)
    rejected = (
        application.coordinator.submit("session-a", skipped),
        application.coordinator.submit("session-a", extra),
        application.coordinator.submit("session-a", same),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.canary_handler.calls == 0
    assert application.acceptance_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r13_canary_replays_and_exports_the_simulated_decision() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _value(primary, "decision") == 1
    assert _value(primary, "evaluated_count") == 8
    assert _value(primary, "blocking_stage") == 0
    assert application.canary_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.canary_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    missing = application.coordinator.submit("session-a", _request("missing", count=5))
    rollback = application.coordinator.submit(
        "session-a",
        _request("rollback", failed="verify_canary", ready=True),
    )
    assert missing.state == "succeeded" and rollback.state == "succeeded"
    assert _value(missing, "decision") == 3
    assert _value(missing, "blocking_stage") == 6
    assert _value(missing, "evaluated_count") == 5
    assert _value(rollback, "decision") == 2
    assert _value(rollback, "blocking_stage") == 8
    assert _value(rollback, "evaluated_count") == 8
    assert application.canary_handler.calls == 3
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "canary_promotion_simulation"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(309, 309), (317, 317), (317, 317)]
    assert provenance.source_refs[0].section_label == "C13-A05"
    assert provenance.source_refs[1].section_label == "C13-A10"
    assert provenance.source_refs[2].section_label == "Figure 13.6"
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C13-A05" in text and "309" in text
    assert "C13-A10" in text and "Figure 13.6" in text and "317" in text
    assert "supplementary" in text and "simulated" in text
    assert "request digest" in text
    assert "Selected build is cand-1." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch13.canary_promotion_simulation_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference is not None
    assert passed[0].evidence_reference.startswith("simulated_promotion|cand-1|")
    assert passed[0].evidence_reference.endswith("|")
    rollback_checks = [
        check
        for check in rollback.result.checks
        if check.check_id == "ch13.canary_promotion_simulation_required_outputs"
    ]
    assert rollback_checks[0].evidence_reference is not None
    assert rollback_checks[0].evidence_reference.startswith("simulated_rollback|base-1|")
    exported_text = _export(application, primary.run_id, "exports/session-a/canary-promotion.json")
    assert "simulated_promotion|cand-1|" in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.canary_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-canary.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.canary_handler.calls == 3
    assert application.runtime.acquire_count == 3  # type: ignore[attr-defined]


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
