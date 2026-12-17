"""Bounded retry dispatch, six stop reasons, and declared resource bounds."""

import copy

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.bounded_retry_diagnostic import (
    _descriptor as descriptor,
)
from utm_lab.estimates.bounded_retry_diagnostic import (
    estimate_bounded_retry as estimate,
)
from utm_lab.estimates.bounded_retry_diagnostic import (
    resolve_bounded_retry as resolve,
)


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "outcomes": ["retryable_error", "retryable_error", "ok"],
        "max_steps": 4,
        "budget": 3,
        "max_retries": 2,
    }
    payload.update(overrides)
    return payload


def test_exact_budget_success_verifies_the_third_attempt() -> None:
    result = estimate(_request())
    assert result.attempts == 3
    assert result.retries_dispatched == 2
    assert result.remaining_budget == 0
    assert result.goal_verified is True
    assert result.stop_reason == "goal_verified"
    assert [step.outcome for step in result.trace] == [
        "retryable_error",
        "retryable_error",
        "ok",
    ]
    assert [step.retry for step in result.trace] == [False, True, True]
    assert [step.consumed for step in result.trace] == [1, 1, 1]
    assert result.trace[2].evidence == 7
    assert result.trace[2].remaining_budget == 0
    assert result.mock_invocations == 3


def test_retry_limit_and_budget_exhaustion() -> None:
    limited = estimate(_request(max_retries=1))
    assert limited.attempts == 2
    assert limited.retries_dispatched == 1
    assert limited.remaining_budget == 1
    assert limited.goal_verified is False
    assert limited.stop_reason == "retry_limit"
    assert [step.outcome for step in limited.trace] == ["retryable_error", "retryable_error"]
    poor = estimate(_request(budget=1))
    assert poor.attempts == 1
    assert poor.retries_dispatched == 0
    assert poor.remaining_budget == 0
    assert poor.goal_verified is False
    assert poor.stop_reason == "budget_exhausted"
    assert poor.trace[0].outcome == "retryable_error"
    assert poor.mock_invocations == 1


def test_terminal_rules_and_guard_precedence() -> None:
    permanent = estimate(
        _request(outcomes=["permanent_error", "ok"])
    )
    assert permanent.attempts == 1
    assert permanent.retries_dispatched == 0
    assert permanent.remaining_budget == 2
    assert permanent.goal_verified is False
    assert permanent.stop_reason == "permanent_error"
    assert len(permanent.trace) == 1
    exact = estimate(_request(outcomes=["ok"], max_steps=1, budget=1, max_retries=0))
    assert exact.goal_verified is True
    assert exact.stop_reason == "goal_verified"
    assert exact.attempts == 1
    assert exact.remaining_budget == 0
    assert exact.trace[0].evidence == 7
    no_retry = estimate(
        _request(outcomes=["retryable_error", "ok"], max_retries=0)
    )
    assert no_retry.attempts == 1
    assert no_retry.retries_dispatched == 0
    assert no_retry.stop_reason == "retry_limit"
    assert no_retry.remaining_budget == 2
    both_zero = estimate(_request(max_steps=0, budget=0))
    assert both_zero.stop_reason == "step_limit"
    assert both_zero.attempts == 0
    assert both_zero.trace == ()
    assert both_zero.mock_invocations == 0
    only_steps = estimate(_request(max_steps=0, budget=3))
    assert only_steps.stop_reason == "step_limit"
    assert only_steps.remaining_budget == 3
    only_budget = estimate(_request(budget=0))
    assert only_budget.stop_reason == "budget_exhausted"
    assert only_budget.attempts == 0
    script = estimate(_request(outcomes=["retryable_error"]))
    assert script.attempts == 1
    assert script.remaining_budget == 2
    assert script.stop_reason == "script_exhausted"
    step_first = estimate(
        _request(outcomes=["retryable_error"], max_steps=1, budget=1, max_retries=2)
    )
    assert step_first.attempts == 1
    assert step_first.remaining_budget == 0
    assert step_first.stop_reason == "step_limit"
    budget_before_script = estimate(
        _request(outcomes=["retryable_error"], max_steps=2, budget=1, max_retries=2)
    )
    assert budget_before_script.stop_reason == "budget_exhausted"
    assert budget_before_script.attempts == 1
    retry_first = estimate(
        _request(
            outcomes=["retryable_error", "retryable_error"],
            max_steps=2,
            budget=2,
            max_retries=1,
        )
    )
    assert retry_first.attempts == 2
    assert retry_first.remaining_budget == 0
    assert retry_first.stop_reason == "retry_limit"
    exhausted_guards = estimate(
        _request(outcomes=["retryable_error"], max_steps=1, budget=1, max_retries=0)
    )
    assert exhausted_guards.attempts == 1
    assert exhausted_guards.remaining_budget == 0
    assert exhausted_guards.stop_reason == "retry_limit"


def test_runs_start_from_a_fresh_script() -> None:
    payload = _request()
    before = copy.deepcopy(payload)
    first = estimate(payload)
    other = estimate(_request(outcomes=["permanent_error"], max_retries=0))
    second = estimate(payload)
    assert payload == before
    assert first == second
    assert other.stop_reason == "permanent_error"
    assert second.mock_invocations == 3
    assert other.mock_invocations == 1


def test_invalid_requests_do_not_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> int | None:
        raise AssertionError("dispatched")

    monkeypatch.setattr("utm_lab.estimates.bounded_retry_diagnostic.execute_mock", fail)
    experiment = descriptor()
    resolved = resolve(experiment, _request())
    assert resolved["max_steps"] == 4
    assert resolved["max_retries"] == 2
    rejected = (
        (_request(outcomes=[]), "outcomes must be a nonempty sequence"),
        (_request(outcomes="ok"), "outcomes requires a list"),
        (_request(outcomes=None), "outcomes rejects explicit null"),
        (_request(outcomes=["failure"]), "outcomes contains an unknown outcome"),
        (_request(outcomes=[True]), "outcomes contains a non-string"),
        (_request(outcomes=["ok"] * 5), "script length exceeds the declared bound"),
        (_request(max_steps=True), "max_steps requires an int"),
        (_request(max_steps=4.0), "max_steps requires an int"),
        (_request(max_steps=-1), "max_steps rejects a negative value"),
        (_request(max_steps=5), "step cap exceeds the declared bound"),
        (_request(max_steps=10**400), "step cap exceeds the declared bound"),
        (_request(budget=None), "budget rejects explicit null"),
        (_request(budget=-1), "budget rejects a negative value"),
        (_request(budget=5), "budget exceeds the declared bound"),
        (_request(max_retries="2"), "max_retries requires an int"),
        (_request(max_retries=-1), "max_retries rejects a negative value"),
        (_request(max_retries=3), "retry count exceeds the declared bound"),
        (
            _request(outcomes=["ok"] * 4, max_steps=4, budget=4, max_retries=2),
            "retry work exceeds the declared bound",
        ),
        (
            _request(outcomes=["ok"] * 4, max_steps=1, budget=4, max_retries=0),
            "trace size exceeds the declared bound",
        ),
        (
            _request(outcomes=["ok"] * 4, max_steps=4, budget=1, max_retries=2),
            "serialized retry output exceeds the declared bound",
        ),
        ({**_request(), "tool_name": "lookup"}, "request contains an unknown parameter"),
    )
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate(payload)


def test_accepted_script_budget_and_output_boundaries() -> None:
    script = estimate(_request(outcomes=["ok", "ok", "ok", "ok"], max_steps=1, budget=1, max_retries=0))
    assert script.goal_verified is True
    assert len(script.outcomes) == 4
    budget = estimate(_request(outcomes=["ok"], max_steps=1, budget=4, max_retries=0))
    assert budget.remaining_budget == 3
    assert budget.stop_reason == "goal_verified"
    fixture = estimate(_request())
    assert fixture.stop_reason == "goal_verified"
    assert len(fixture.outputs) == 7
