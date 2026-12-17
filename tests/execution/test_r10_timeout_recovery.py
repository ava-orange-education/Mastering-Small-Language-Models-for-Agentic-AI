"""Packaged catalog, coordinator, replay, and export for timeout recovery."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch10.bounded_timeout_recovery"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "response_script": ["timeout", "success"],
        "max_attempts": 2,
        "call_budget": 2,
        "request_key": "k",
        "expected_source": "s",
        "allow_cache_reuse": True,
        "allowed_cache_age": 4,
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


def test_r10_recovery_discovery_and_oversized_metadata_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert next(item for item in discovered if item.experiment_id == _EXPERIMENT).experiment_version == "0.1.0"
    chapter10 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_10")
    assert chapter10.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("oversized", request_key="a" * 9, call_budget=0),
    )
    unknown = application.coordinator.submit(
        "session-a",
        _request("unknown", response_script=["success", "nope"]),
    )
    assert rejected.state == "rejected" and unknown.state == "rejected"
    assert rejected.result is None and unknown.result is None
    assert application.recovery_handler.calls == 0
    assert application.recovery_handler.mock_calls == 0
    assert application.chain_handler.calls == 0
    assert application.dispatch_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r10_recovery_replays_and_exports_every_outcome() -> None:
    application = compose()
    direct = application.coordinator.submit("session-a", _request("direct"))
    assert direct.state == "succeeded"
    assert direct.result is not None and direct.resolved_request is not None
    assert _scalar(direct, "outcome") == 2
    assert _scalar(direct, "score") == 0.6
    assert _scalar(direct, "call_count") == 2
    assert _scalar(direct, "retry_count") == 1
    assert _scalar(direct, "remaining_budget") == 0
    assert _scalar(direct, "observation_origin") == 1
    assert _scalar(direct, "cache_decision") == 0
    assert application.recovery_handler.calls == 1
    assert application.recovery_handler.mock_calls == 2
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("direct"))
    assert replay.run_id == direct.run_id
    assert replay.result == direct.result
    assert application.recovery_handler.calls == 1
    assert application.recovery_handler.mock_calls == 2
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = direct.result.provenance
    assert provenance.evidence_scope == "bounded_timeout_recovery"
    assert provenance.resolved_inputs_digest == direct.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(233, 233), (236, 236), (236, 236), (246, 246)]
    assert provenance.source_refs[0].section_label == "C10-A03"
    assert provenance.source_refs[2].code_ids == ("Code 10.2.json",)
    assert provenance.source_refs[3].section_label == "Solved timeout recovery exercise"
    text = " ".join(provenance.limitations)
    assert "233" in text and "236" in text and "246" in text
    assert "C10-A03" in text and "C10-A07" in text and "Code 10.2.json" in text
    assert "supplementary" in text and "0.6" in text and "0.7" in text
    assert "timeout,success" in text and "request digest" in text
    passed = [
        check
        for check in direct.result.checks
        if check.check_id == "ch10.bounded_timeout_recovery_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("attempt order, actual invocation counts")
    runs = {"direct": direct}
    runs["cache"] = application.coordinator.submit(
        "session-a",
        _request(
            "cache",
            max_attempts=1,
            call_budget=2,
            cache_key="k",
            cache_source="s",
            cache_age=4,
        ),
    )
    runs["unresolved"] = application.coordinator.submit(
        "session-a",
        _request(
            "unresolved",
            max_attempts=1,
            allow_cache_reuse=False,
            cache_key="k",
            cache_source="s",
            cache_age=4,
        ),
    )
    runs["invalid"] = application.coordinator.submit(
        "session-a",
        _request("invalid", response_script=["invalid_response", "success"]),
    )
    runs["budget"] = application.coordinator.submit("session-a", _request("budget", call_budget=0))
    assert _scalar(runs["cache"], "outcome") == 4
    assert _scalar(runs["cache"], "score") == 0.7
    assert _scalar(runs["cache"], "observation_origin") == 2
    assert _scalar(runs["cache"], "cache_decision") == 1
    assert _scalar(runs["cache"], "call_count") == 1
    assert _scalar(runs["cache"], "remaining_budget") == 1
    assert _scalar(runs["unresolved"], "outcome") == 5
    assert _scalar(runs["unresolved"], "cache_decision") == 2
    assert all(item.output_id != "score" for item in runs["unresolved"].result.outputs)
    assert _scalar(runs["invalid"], "outcome") == 3
    assert _scalar(runs["invalid"], "call_count") == 1
    assert _scalar(runs["invalid"], "cache_decision") == 0
    assert _scalar(runs["budget"], "outcome") == 1
    assert _scalar(runs["budget"], "call_count") == 0
    assert _scalar(runs["budget"], "cache_decision") == 0
    for name, run in runs.items():
        assert run.state == "succeeded" and run.result is not None
        exported_text = _export(application, "session-a", run.run_id, name)
        exported = ExportEnvelope.model_validate(json.loads(exported_text))
        assert exported.provenance == run.result.provenance
        assert exported.results.outputs == run.result.outputs
        assert "NaN" not in exported_text and "Infinity" not in exported_text
        assert _finite(exported_text)
    assert application.recovery_handler.calls == 5
    assert application.recovery_handler.mock_calls == 5
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            direct.run_id,
            "exports/stolen-timeout-recovery.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.recovery_handler.calls == 5
    assert application.recovery_handler.mock_calls == 5
    assert application.chain_handler.calls == 0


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
