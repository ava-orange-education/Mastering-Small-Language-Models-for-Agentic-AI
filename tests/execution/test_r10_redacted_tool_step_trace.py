"""Packaged catalog, coordinator, replay, and export for the redacted trace."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest
from utm_lab.estimates.redacted_tool_step_trace import (
    ACCOUNT_SENTINEL,
    EXCEPTION_SENTINEL,
    OBSERVATION_SENTINEL,
    TOKEN_SENTINEL,
)

_EXPERIMENT = "ch10.redacted_tool_step_trace"
_SECRETS = (ACCOUNT_SENTINEL, TOKEN_SENTINEL, OBSERVATION_SENTINEL, EXCEPTION_SENTINEL)


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "scenario": "admitted_valid_result",
        "start_ms": 100,
        "end_ms": 107,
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


def _scalar(run: object, output_id: str) -> int | float:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None
    return scalar.value


def _export(application: object, session_id: str, run_id: str, name: str) -> str:
    artifact = application.coordinator.export_run(  # type: ignore[attr-defined]
        session_id,
        run_id,
        f"exports/{session_id}/{name}.json",
    )
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    return body.decode("utf-8")


def test_r10_trace_discovery_and_a_reversed_clock_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert next(item for item in discovered if item.experiment_id == _EXPERIMENT).experiment_version == "0.1.0"
    chapter10 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_10")
    assert chapter10.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("reversed", start_ms=107, end_ms=100),
    )
    unknown = application.coordinator.submit("session-a", _request("unknown", scenario="ok"))
    assert rejected.state == "rejected" and unknown.state == "rejected"
    assert rejected.result is None and unknown.result is None
    assert application.redacted_handler.calls == 0
    assert application.redacted_handler.mock_calls == 0
    assert application.recovery_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r10_trace_replays_and_exports_every_outcome() -> None:
    application = compose()
    verified = application.coordinator.submit("session-a", _request("verified"))
    assert verified.state == "succeeded"
    assert verified.result is not None and verified.resolved_request is not None
    assert _scalar(verified, "outcome") == 2
    assert _scalar(verified, "dispatch_count") == 1
    assert _scalar(verified, "elapsed_ms") == 7
    assert _scalar(verified, "observation") == 1
    assert application.redacted_handler.calls == 1
    assert application.redacted_handler.mock_calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("verified"))
    assert replay.run_id == verified.run_id
    assert replay.result == verified.result
    assert application.redacted_handler.calls == 1
    assert application.redacted_handler.mock_calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = verified.result.provenance
    assert provenance.evidence_scope == "redacted_tool_step_trace"
    assert provenance.resolved_inputs_digest == verified.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(244, 244), (244, 244)]
    assert provenance.source_refs[0].section_label == "C10-A14"
    assert provenance.source_refs[1].code_ids == ("Code 10.6.py",)
    text = " ".join(provenance.limitations)
    assert "244" in text and "C10-A14" in text and "Code 10.6.py" in text
    assert "supplementary" in text and "ledger_lookup" in text and "redacted" in text
    assert "request digest" in text
    passed = [
        check
        for check in verified.result.checks
        if check.check_id == "ch10.redacted_tool_step_trace_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("stage order, validation gating")
    runs = {"verified": verified}
    runs["rejected"] = application.coordinator.submit(
        "session-a",
        _request("rejected", scenario="validation_rejected"),
    )
    runs["failed"] = application.coordinator.submit(
        "session-a",
        _request("failed", scenario="execution_error"),
    )
    runs["invalid"] = application.coordinator.submit(
        "session-a",
        _request("invalid", scenario="invalid_result"),
    )
    assert _scalar(runs["rejected"], "outcome") == 1
    assert _scalar(runs["rejected"], "dispatch_count") == 0
    assert all(item.output_id != "observation" for item in runs["rejected"].result.outputs)
    assert _scalar(runs["failed"], "outcome") == 3
    assert _scalar(runs["failed"], "dispatch_count") == 1
    assert _scalar(runs["invalid"], "outcome") == 4
    assert _scalar(runs["invalid"], "dispatch_count") == 1
    assert all(item.output_id != "observation" for item in runs["invalid"].result.outputs)
    for name, run in runs.items():
        assert run.state == "succeeded" and run.result is not None
        exported_text = _export(application, "session-a", run.run_id, name)
        exported = ExportEnvelope.model_validate(json.loads(exported_text))
        assert exported.provenance == run.result.provenance
        assert exported.results.outputs == run.result.outputs
        assert "redacted" in exported_text
        assert "NaN" not in exported_text and "Infinity" not in exported_text
        assert all(secret not in exported_text for secret in _SECRETS)
        assert _finite(exported_text)
    assert application.redacted_handler.calls == 4
    assert application.redacted_handler.mock_calls == 3
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            verified.run_id,
            "exports/stolen-redacted-trace.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.redacted_handler.calls == 4
    assert application.redacted_handler.mock_calls == 3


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
