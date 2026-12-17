"""Packaged catalog, coordinator, replay, and export for bounded retries."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch08.bounded_retry_diagnostic"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "outcomes": ["retryable_error", "retryable_error", "ok"],
        "max_steps": 4,
        "budget": 3,
        "max_retries": 2,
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


def test_r08_retry_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(
        item.experiment_id == _EXPERIMENT and item.experiment_version == "0.1.0"
        for item in discovered
    )
    chapter8 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_08")
    assert chapter8.experiment_ids[1] == _EXPERIMENT
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", outcomes=[]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.bounded_handler.calls == 0
    assert application.bounded_handler.mock_calls == 0
    assert application.mock_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r08_retry_submit_replays_and_exports_success_and_failure() -> None:
    application = compose()
    run = application.coordinator.submit("session-a", _request("verify"))
    assert run.state == "succeeded"
    assert run.result is not None and run.resolved_request is not None
    assert _scalar(run, "attempts") == 3
    assert _scalar(run, "retries_dispatched") == 2
    assert _scalar(run, "remaining_budget") == 0
    assert _scalar(run, "goal_verified") == 1
    assert _scalar(run, "stop_reason") == 1
    assert _scalar(run, "mock_invocations") == 3
    trace = {item.output_id: item for item in run.result.outputs}["trace"].table
    assert trace is not None
    assert [row[1].value for row in trace.rows] == [2, 2, 1]
    assert trace.rows[2][2].value == 7
    assert [row[3].value for row in trace.rows] == [0, 1, 1]
    assert application.bounded_handler.calls == 1
    assert application.bounded_handler.mock_calls == 3
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("verify"))
    assert replay.run_id == run.run_id
    assert replay.result == run.result
    assert application.bounded_handler.calls == 1
    assert application.bounded_handler.mock_calls == 3
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = run.result.provenance
    assert provenance.evidence_scope == "bounded_retry_diagnostic"
    assert provenance.resolved_inputs_digest == run.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(191, 195), (191, 195), (194, 195)]
    labels = [ref.section_label for ref in provenance.source_refs]
    assert labels == [
        "Chapter 8 §2 C08-W01",
        "Chapter 8 §2 C08-A02",
        "Chapter 8 §2 C08-M02",
    ]
    text = " ".join(provenance.limitations)
    assert "191" in text and "195" in text and "194" in text
    assert "C08-W01" in text and "C08-A02" in text and "C08-M02" in text
    assert "supplemental extensions" in text
    assert "one budget unit" in text
    assert "step_limit" in text and "script_exhausted" in text and "retry_limit" in text
    assert "retryable_error, retryable_error, ok" in text
    assert "request digest" in text
    passed = [
        check
        for check in run.result.checks
        if check.check_id == "ch08.bounded_retry_diagnostic_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        run.run_id,
        "exports/session-a/bounded-retry-pass.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == provenance
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    failed = application.coordinator.submit("session-a", _request("limit", max_retries=1))
    assert failed.state == "succeeded"
    assert failed.result is not None
    assert _scalar(failed, "goal_verified") == 0
    assert _scalar(failed, "stop_reason") == 3
    assert _scalar(failed, "attempts") == 2
    failed_artifact = application.coordinator.export_run(
        "session-a",
        failed.run_id,
        "exports/session-a/bounded-retry-fail.json",
    )
    failed_body = application.storage.read(failed_artifact.storage_key)
    assert failed_body is not None
    failed_text = failed_body.decode("utf-8")
    failed_export = ExportEnvelope.model_validate(json.loads(failed_text))
    assert failed_export.provenance == failed.result.provenance
    assert "NaN" not in failed_text and "Infinity" not in failed_text
    assert "not_verified" in failed_text
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            run.run_id,
            "exports/stolen-bounded-retry.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.bounded_handler.calls == 2
    assert application.bounded_handler.mock_calls == 5
    assert application.mock_handler.calls == 0
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
