"""Independent fixtures for bounded timeout recovery."""

import json
import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import timeout_recovery as recovery
from utm_lab.estimates.timeout_recovery import estimate_timeout_recovery


def _raw(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "response_script": ["timeout", "success"],
        "max_attempts": 2,
        "call_budget": 2,
        "request_key": "k",
        "expected_source": "s",
        "allow_cache_reuse": True,
        "allowed_cache_age": 4,
    }
    values.update(overrides)
    return values


def _cache(**overrides: object) -> dict[str, object]:
    values = _raw(
        cache_key="k",
        cache_source="s",
        cache_age=4,
    )
    values.update(overrides)
    return values


def test_timeout_then_success_uses_two_calls_and_no_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_reads: list[str] = []
    monkeypatch.setattr(recovery, "read_cache", lambda: cache_reads.append("cache"))
    result = estimate_timeout_recovery(_cache())
    assert result.outcome == "direct_mock_success"
    assert result.score == 0.6
    assert result.observation_origin == "direct_mock"
    assert (result.call_count, result.retry_count, result.remaining_budget) == (2, 1, 0)
    assert [attempt.fixture for attempt in result.attempts] == ["timeout", "success"]
    assert result.attempts[0].observation is None
    assert result.attempts[1].observation == 0.6
    assert result.cache_decision == "not_consulted"
    assert cache_reads == []
    assert all(fact.status == "not_evaluated" for fact in result.eligibility)


def test_terminal_timeout_uses_a_matching_cache_at_the_age_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[str] = []
    original = recovery.execute_read

    def spy(fixture: str) -> float | None:
        reads.append(fixture)
        return original(fixture)

    monkeypatch.setattr(recovery, "execute_read", spy)
    by_attempts = estimate_timeout_recovery(_cache(max_attempts=1, call_budget=2))
    by_budget = estimate_timeout_recovery(_cache(max_attempts=2, call_budget=1))
    assert by_attempts.outcome == "cache_fallback"
    assert by_budget.outcome == "cache_fallback"
    assert by_attempts.score == 0.7 and by_budget.score == 0.7
    assert by_attempts.observation_origin == "cache_fallback"
    assert by_attempts.call_count == 1 and by_attempts.retry_count == 0
    assert by_attempts.remaining_budget == 1
    assert by_attempts.stop_reason == "attempt_cap"
    assert by_budget.call_count == 1 and by_budget.remaining_budget == 0
    assert by_budget.stop_reason == "budget"
    assert reads == ["timeout", "timeout"]
    assert all(fact.status == "holds" for fact in by_attempts.eligibility)


def test_ineligible_cache_and_script_exhaustion_leave_timeout_unresolved() -> None:
    blocked = {
        "absent": _raw(response_script=["timeout"], max_attempts=2, call_budget=2),
        "disallowed": _cache(allow_cache_reuse=False, max_attempts=1),
        "stale": _cache(cache_age=5, allowed_cache_age=4, max_attempts=1),
        "wrong_key": _cache(cache_key="other", max_attempts=1),
        "wrong_source": _cache(cache_source="other", max_attempts=1),
        "script": _cache(response_script=["timeout"], max_attempts=2, call_budget=2, allow_cache_reuse=False),
    }
    for name, values in blocked.items():
        result = estimate_timeout_recovery(values)
        assert result.outcome == "timeout_unresolved", name
        assert result.score is None
        assert result.observation_origin == "none"
        assert result.cache_decision == "ineligible"
        assert result.call_count == 1
    exact = estimate_timeout_recovery(_cache(cache_age=0, allowed_cache_age=0, max_attempts=1))
    assert exact.outcome == "cache_fallback"
    exhausted = estimate_timeout_recovery(
        _cache(response_script=["timeout"], max_attempts=2, call_budget=2)
    )
    assert exhausted.outcome == "cache_fallback"
    assert exhausted.stop_reason == "script_exhausted"
    assert exhausted.remaining_budget == 1


def test_invalid_success_and_zero_budget_do_not_consult_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_reads: list[str] = []
    monkeypatch.setattr(recovery, "read_cache", lambda: cache_reads.append("cache"))
    invalid = estimate_timeout_recovery(
        _cache(response_script=["invalid_response", "success"], max_attempts=2, call_budget=2)
    )
    success = estimate_timeout_recovery(_cache(response_script=["success", "timeout"]))
    idle = estimate_timeout_recovery(_cache(call_budget=0))
    assert invalid.outcome == "invalid_response"
    assert invalid.call_count == 1 and invalid.retry_count == 0
    assert invalid.score is None and invalid.cache_decision == "not_consulted"
    assert success.outcome == "direct_mock_success"
    assert success.call_count == 1 and success.remaining_budget == 1
    assert success.cache_decision == "not_consulted"
    assert idle.outcome == "budget_exhausted"
    assert (idle.call_count, idle.retry_count, idle.remaining_budget) == (0, 0, 0)
    assert idle.cache_decision == "not_consulted"
    assert idle.attempts == ()
    assert cache_reads == []
    exported = json.dumps(invalid.model_dump(mode="json"))
    assert "NaN" not in exported and "Infinity" not in exported
    _assert_finite(json.loads(exported))


def test_preflight_rejects_unused_malformed_metadata_before_mocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    original = recovery.execute_read
    monkeypatch.setattr(recovery, "execute_read", lambda fixture: calls.append(fixture))
    rejected = (
        _raw(response_script=[]),
        _raw(response_script=["success", "success", "success"]),
        _raw(response_script=["success", "nope"]),
        _raw(response_script="timeout"),
        _raw(max_attempts=True),
        _raw(max_attempts=0),
        _raw(max_attempts=3),
        _raw(call_budget=-1),
        _raw(call_budget=3),
        _raw(call_budget="2"),
        _raw(request_key=""),
        _raw(request_key="a" * 9),
        _raw(expected_source="b" * 9),
        _raw(allowed_cache_age=-1),
        _raw(allowed_cache_age=9),
        _raw(cache_key="k"),
        _cache(cache_age=-1, response_script=["success"]),
        _cache(cache_key="c" * 9, response_script=["success"], call_budget=0),
        _raw(request_key="abcde"),
        _raw(expected_source="abcde"),
        _raw(response_script=["invalid_response", "success"], request_key="kk"),
        {**_raw(), "retry": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_timeout_recovery(values)
    assert calls == []
    monkeypatch.setattr(recovery, "execute_read", original)
    admitted_work = estimate_timeout_recovery(_raw(request_key="abcd"))
    admitted_trace = estimate_timeout_recovery(_raw(expected_source="abcd"))
    admitted_serial = estimate_timeout_recovery(
        _raw(response_script=["invalid_response", "success"], request_key="k")
    )
    assert admitted_work.outcome == "direct_mock_success"
    assert admitted_trace.outcome == "direct_mock_success"
    assert admitted_serial.outcome == "invalid_response"
    first = estimate_timeout_recovery(_raw())
    second = estimate_timeout_recovery(_raw())
    assert first == second


def _assert_finite(value: object) -> None:
    if isinstance(value, float):
        assert math.isfinite(value)
    elif isinstance(value, dict):
        for item in value.values():
            _assert_finite(item)
    elif isinstance(value, list):
        for item in value:
            _assert_finite(item)
