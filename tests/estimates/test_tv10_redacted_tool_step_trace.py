"""Independent fixtures for the redacted tool-step trace."""

import json

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import redacted_tool_step_trace as trace
from utm_lab.estimates.redacted_tool_step_trace import (
    ACCOUNT_SENTINEL,
    EXCEPTION_SENTINEL,
    OBSERVATION_SENTINEL,
    TOKEN_SENTINEL,
    estimate_redacted_tool_step,
)

_SECRETS = (ACCOUNT_SENTINEL, TOKEN_SENTINEL, OBSERVATION_SENTINEL, EXCEPTION_SENTINEL)


def _raw(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "scenario": "admitted_valid_result",
        "start_ms": 100,
        "end_ms": 107,
    }
    values.update(overrides)
    return values


def test_admitted_result_redacts_arguments_and_elapsed_time_is_exact() -> None:
    result = estimate_redacted_tool_step(_raw())
    assert result.outcome == "verified"
    assert result.dispatch_count == 1
    assert result.elapsed_ms == 7
    assert result.observation == 1
    assert result.tool_name == "ledger_lookup"
    assert [item.name for item in result.arguments] == ["account_ref", "token"]
    assert [item.value for item in result.arguments] == ["redacted", "redacted"]
    assert [stage.stage for stage in result.stages] == [
        "validation",
        "execution",
        "result_validation",
    ]
    assert result.stages[0].status == "admitted"
    assert result.stages[1].status == "dispatched"
    assert result.stages[2].status == "verified"
    assert _clean(result)


def test_rejection_error_and_invalid_result_are_distinct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    original = trace.execute_tool

    def spy(scenario: str) -> object:
        calls.append(scenario)
        return original(scenario)

    monkeypatch.setattr(trace, "execute_tool", spy)
    rejected = estimate_redacted_tool_step(_raw(scenario="validation_rejected"))
    failed = estimate_redacted_tool_step(_raw(scenario="execution_error"))
    invalid = estimate_redacted_tool_step(_raw(scenario="invalid_result"))
    assert rejected.outcome == "validation_rejected"
    assert rejected.execution_status == "not_run"
    assert rejected.dispatch_count == 0
    assert rejected.observation is None
    assert [item.value for item in rejected.arguments] == ["redacted", "redacted"]
    assert failed.outcome == "execution_error"
    assert invalid.outcome == "invalid_result"
    assert failed.dispatch_count == 1 and invalid.dispatch_count == 1
    assert failed.observation is None and invalid.observation is None
    assert failed.reason == "execution_failed"
    assert invalid.reason == "observation_rejected"
    assert calls == ["execution_error", "invalid_result"]
    assert failed.mock_invocations == 1 and rejected.mock_invocations == 0
    for result in (rejected, failed, invalid):
        assert _clean(result)


def test_equal_clock_readings_have_zero_elapsed_and_fresh_runs() -> None:
    first = estimate_redacted_tool_step(_raw(start_ms=100, end_ms=100))
    second = estimate_redacted_tool_step(_raw(start_ms=0, end_ms=0))
    repeat = estimate_redacted_tool_step(_raw(start_ms=100, end_ms=100))
    assert first.elapsed_ms == 0 and first.outcome == "verified"
    assert second.elapsed_ms == 0 and second.dispatch_count == 1
    assert first == repeat


def test_preflight_rejects_bad_clocks_before_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(trace, "execute_tool", lambda scenario: calls.append(scenario))
    rejected = (
        _raw(scenario="ok"),
        _raw(scenario=None),
        _raw(start_ms=True),
        _raw(end_ms="107"),
        _raw(end_ms=107.0),
        _raw(start_ms=-1),
        _raw(end_ms=-1),
        _raw(start_ms=107, end_ms=100),
        _raw(start_ms=1001),
        _raw(end_ms=1001),
        _raw(start_ms=1000, end_ms=1000),
        _raw(end_ms=1000),
        _raw(end_ms=108),
        {**_raw(), "retry": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_redacted_tool_step(values)
    assert calls == []


def _clean(result: object) -> bool:
    text = json.dumps(result.model_dump(mode="json"))  # type: ignore[attr-defined]
    return all(secret not in text for secret in _SECRETS)
