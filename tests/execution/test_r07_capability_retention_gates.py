"""Packaged catalog, coordinator, replay, and export for capability retention gates."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch07.capability_retention_gates"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "base_scores": [80, 40, 0, -10, 0.5],
        "adapted_scores": [72, 48, 5, -12, 0.25],
        "tiny_threshold": 1,
        "base_target": 60,
        "adapted_target": 70,
        "minimum_target_gain": 10,
        "minimum_retention": 85,
        "required_behavior": True,
    }
    parameters.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=parameters,
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    assert result is not None
    outputs = {item.output_id: item for item in result.outputs}
    scalar = outputs[output_id].scalar
    assert scalar is not None
    return scalar.value


def test_r07_capability_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(
        item.experiment_id == _EXPERIMENT and item.experiment_version == "0.1.0"
        for item in discovered
    )
    chapter7 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_07")
    assert chapter7.experiment_ids == (
        "ch07.lora_forward_merge_equivalence",
        "ch07.weighted_lora_composition",
        _EXPERIMENT,
    )
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", base_scores=[]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.capability_handler.calls == 0
    assert application.weighted_handler.calls == 0
    assert application.lora_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r07_capability_submit_replays_and_exports_pass_and_fail() -> None:
    application = compose()
    run = application.coordinator.submit("session-a", _request("retain"))
    assert run.state == "succeeded"
    assert run.result is not None and run.resolved_request is not None
    assert _scalar(run, "eligible_count") == 3
    assert _scalar(run, "overall_pass") == 1
    assert _scalar(run, "target_gate") == 1
    assert _scalar(run, "retention_gate") == 1
    assert _scalar(run, "behavior_gate") == 1
    assert math.isclose(_scalar(run, "target_gain"), 10.0, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    outputs = {item.output_id: item for item in run.result.outputs}
    mean = outputs["mean_retention"].table
    assert mean is not None and mean.rows[0][0].value is not None
    assert math.isclose(mean.rows[0][0].value, 260.0 / 3.0, rel_tol=1e-12, abs_tol=1e-12)
    flags = outputs["tiny_baselines"].table
    assert flags is not None
    assert [row[1].value for row in flags.rows] == [0, 0, 0, 0, 1]
    assert application.capability_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("retain"))
    assert replay.run_id == run.run_id
    assert replay.result == run.result
    assert application.capability_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = run.result.provenance
    assert provenance.evidence_scope == "analytical_capability_retention_gates"
    assert provenance.resolved_inputs_digest == run.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(177, 179), (177, 179), (179, 179)]
    text = " ".join(provenance.limitations)
    assert "C07-M10" in text and "177" in text and "179" in text
    assert "Figure 7.6" in text
    assert "higher-is-better" in text and "meaningful zero" in text
    assert "nonpositive_baseline" in text
    assert "inclusive" in text or ">=" in text
    assert "request digest" in text
    assert "Required behavior is True" in text
    passed = [
        check
        for check in run.result.checks
        if check.check_id == "ch07.capability_retention_gates_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        run.run_id,
        "exports/session-a/capability-retention-pass.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == provenance
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert exported.normalized_parameters["required_behavior"] is True
    assert exported.normalized_parameters["minimum_retention"] == 85.0
    failed = application.coordinator.submit(
        "session-a",
        _request(
            "unavailable",
            base_scores=[0, -10],
            adapted_scores=[5, -12],
        ),
    )
    assert failed.state == "succeeded"
    assert failed.result is not None
    assert _scalar(failed, "overall_pass") == 0
    assert _scalar(failed, "retention_gate") == 0
    assert _scalar(failed, "target_gate") == 1
    failed_mean = {item.output_id: item for item in failed.result.outputs}["mean_retention"].table
    assert failed_mean is not None
    assert failed_mean.rows[0][0].state == "unavailable"
    assert failed_mean.rows[0][0].value is None
    assert failed_mean.rows[0][0].reason_code == "no_eligible_retention"
    failed_artifact = application.coordinator.export_run(
        "session-a",
        failed.run_id,
        "exports/session-a/capability-retention-fail.json",
    )
    failed_body = application.storage.read(failed_artifact.storage_key)
    assert failed_body is not None
    failed_text = failed_body.decode("utf-8")
    failed_export = ExportEnvelope.model_validate(json.loads(failed_text))
    assert failed_export.provenance == failed.result.provenance
    assert "NaN" not in failed_text and "Infinity" not in failed_text
    assert "no_eligible_retention" in failed_text
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            run.run_id,
            "exports/stolen-capability-retention.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.capability_handler.calls == 2
    assert application.weighted_handler.calls == 0
    assert application.lora_handler.calls == 0
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
