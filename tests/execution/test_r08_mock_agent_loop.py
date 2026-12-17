"""Packaged catalog, coordinator, replay, and export for the mock agent loop."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch08.mock_agent_loop"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "scenario": "lookup_then_add",
        "allow_add": True,
        "max_steps": 3,
        "budget": 3,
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


def test_r08_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(
        item.experiment_id == _EXPERIMENT and item.experiment_version == "0.1.0"
        for item in discovered
    )
    chapter8 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_08")
    assert chapter8.experiment_ids[0] == _EXPERIMENT
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", scenario="missing"))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.mock_handler.calls == 0
    assert application.mock_handler.tool_calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r08_submit_replays_and_exports_success_and_denial() -> None:
    application = compose()
    run = application.coordinator.submit("session-a", _request("verify"))
    assert run.state == "succeeded"
    assert run.result is not None and run.resolved_request is not None
    assert _scalar(run, "goal_verified") == 1
    assert _scalar(run, "proposal_count") == 2
    assert _scalar(run, "dispatch_count") == 2
    assert _scalar(run, "remaining_budget") == 1
    assert _scalar(run, "stop_reason") == 1
    assert _scalar(run, "lookup_invocations") == 1
    assert _scalar(run, "add_invocations") == 1
    trace = {item.output_id: item for item in run.result.outputs}["trace"].table
    assert trace is not None
    assert [row[1].value for row in trace.rows] == [1, 2]
    assert [row[2].value for row in trace.rows] == [1, 1]
    assert trace.rows[1][3].value == 4
    assert application.mock_handler.calls == 1
    assert application.mock_handler.tool_calls == 2
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("verify"))
    assert replay.run_id == run.run_id
    assert replay.result == run.result
    assert application.mock_handler.calls == 1
    assert application.mock_handler.tool_calls == 2
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = run.result.provenance
    assert provenance.evidence_scope == "bounded_mock_agent_loop"
    assert provenance.resolved_inputs_digest == run.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(191, 195), (194, 195), (202, 203)]
    assert provenance.source_refs[2].code_ids == ("Code 8.3.py",)
    text = " ".join(provenance.limitations)
    assert "C08-W01" in text and "191" in text and "195" in text
    assert "C08-M02" in text and "194" in text
    assert "Code 8.3.py" in text and "202" in text and "203" in text
    assert "supplemental extensions" in text
    assert "one budget unit" in text
    assert "step_limit" in text and "budget_exhausted" in text
    assert "Scenario is lookup_then_add" in text
    assert "request digest" in text
    passed = [
        check
        for check in run.result.checks
        if check.check_id == "ch08.mock_agent_loop_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        run.run_id,
        "exports/session-a/mock-agent-pass.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == provenance
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert exported.normalized_parameters["allow_add"] is True
    denied = application.coordinator.submit("session-a", _request("deny", allow_add=False))
    assert denied.state == "succeeded"
    assert denied.result is not None
    assert _scalar(denied, "goal_verified") == 0
    assert _scalar(denied, "stop_reason") == 2
    assert _scalar(denied, "dispatch_count") == 1
    denied_trace = {item.output_id: item for item in denied.result.outputs}["trace"].table
    assert denied_trace is not None
    assert denied_trace.rows[1][2].value == 0
    assert denied_trace.rows[1][3].state == "unavailable"
    assert denied_trace.rows[1][3].value is None
    denied_artifact = application.coordinator.export_run(
        "session-a",
        denied.run_id,
        "exports/session-a/mock-agent-denied.json",
    )
    denied_body = application.storage.read(denied_artifact.storage_key)
    assert denied_body is not None
    denied_text = denied_body.decode("utf-8")
    denied_export = ExportEnvelope.model_validate(json.loads(denied_text))
    assert denied_export.provenance == denied.result.provenance
    assert "NaN" not in denied_text and "Infinity" not in denied_text
    assert "not_dispatched" in denied_text
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            run.run_id,
            "exports/stolen-mock-agent.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.mock_handler.calls == 2
    assert application.mock_handler.tool_calls == 3
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
