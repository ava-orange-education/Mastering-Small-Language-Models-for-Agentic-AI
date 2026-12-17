"""Bounded mock agent loop, host admission, and declared resource bounds."""

import copy

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.mock_agent_loop import _descriptor as descriptor
from utm_lab.estimates.mock_agent_loop import admit_tool
from utm_lab.estimates.mock_agent_loop import estimate_mock_agent_loop as estimate
from utm_lab.estimates.mock_agent_loop import resolve_mock_agent_loop as resolve


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "scenario": "lookup_then_add",
        "allow_add": True,
        "max_steps": 3,
        "budget": 3,
    }
    payload.update(overrides)
    return payload


def test_addition_is_admitted_and_verifies_the_goal() -> None:
    result = estimate(_request())
    assert result.proposal_count == 2
    assert result.dispatch_count == 2
    assert result.remaining_budget == 1
    assert result.goal_verified is True
    assert result.stop_reason == "goal_verified"
    assert [step.tool for step in result.trace] == ["lookup", "add"]
    assert [step.admitted for step in result.trace] == [True, True]
    assert [step.observation for step in result.trace] == [2, 4]
    assert result.lookup_invocations == 1
    assert result.add_invocations == 1
    assert result.trace[0].dispatch_count == 1
    assert result.trace[1].dispatch_count == 2
    assert result.trace[1].remaining_budget == 1


def test_denied_addition_does_not_dispatch_or_charge(monkeypatch: pytest.MonkeyPatch) -> None:
    from utm_lab.estimates import mock_agent_loop as module

    calls: list[str] = []
    original = module.execute_tool

    def spy(tool: str, arguments: tuple[int, ...], scenario: str) -> int:
        calls.append(tool)
        return original(tool, arguments, scenario)

    monkeypatch.setattr(module, "execute_tool", spy)
    result = estimate(_request(allow_add=False))
    assert calls == ["lookup"]
    assert result.proposal_count == 2
    assert result.dispatch_count == 1
    assert result.remaining_budget == 2
    assert result.goal_verified is False
    assert result.stop_reason == "policy_denied"
    assert result.trace[1].tool == "add"
    assert result.trace[1].admitted is False
    assert result.trace[1].observation is None
    assert result.trace[1].dispatch_count == 1
    assert result.trace[1].remaining_budget == 2
    assert result.add_invocations == 0


def test_lookup_only_and_every_stop_reason() -> None:
    lookup = estimate(_request(scenario="lookup_only", allow_add=False))
    assert lookup.proposal_count == 1
    assert lookup.dispatch_count == 1
    assert lookup.remaining_budget == 2
    assert lookup.trace[0].observation == 1
    assert lookup.goal_verified is True
    assert lookup.stop_reason == "goal_verified"
    assert lookup.add_invocations == 0
    exhausted = estimate(_request(budget=0))
    assert exhausted.proposal_count == 0
    assert exhausted.dispatch_count == 0
    assert exhausted.trace == ()
    assert exhausted.stop_reason == "budget_exhausted"
    no_steps = estimate(_request(max_steps=0, budget=0))
    assert no_steps.stop_reason == "step_limit"
    assert no_steps.proposal_count == 0
    positive_budget = estimate(_request(max_steps=0, budget=3))
    assert positive_budget.stop_reason == "step_limit"
    assert positive_budget.proposal_count == 0
    assert positive_budget.remaining_budget == 3
    after_lookup = estimate(_request(max_steps=3, budget=1))
    assert after_lookup.proposal_count == 1
    assert after_lookup.dispatch_count == 1
    assert after_lookup.remaining_budget == 0
    assert after_lookup.add_invocations == 0
    assert after_lookup.stop_reason == "budget_exhausted"
    both_limits = estimate(_request(max_steps=1, budget=1))
    assert both_limits.proposal_count == 1
    assert both_limits.remaining_budget == 0
    assert both_limits.stop_reason == "step_limit"
    exact = estimate(_request(max_steps=2, budget=2))
    assert exact.goal_verified is True
    assert exact.stop_reason == "goal_verified"
    assert exact.proposal_count == 2
    assert exact.dispatch_count == 2
    assert exact.remaining_budget == 0
    assert exact.trace[1].observation == 4


def test_runs_are_fresh_and_host_checks_are_independent() -> None:
    payload = _request()
    before = copy.deepcopy(payload)
    first = estimate(payload)
    denied = estimate(_request(allow_add=False))
    second = estimate(payload)
    assert payload == before
    assert first == second
    assert denied.add_invocations == 0
    assert second.add_invocations == 1
    admitted, reason = admit_tool("lookup", (), allow_add=False, remaining_budget=1)
    assert admitted is True and reason == "admitted"
    denied_tool, denied_reason = admit_tool("unlisted", (), allow_add=True, remaining_budget=1)
    assert denied_tool is False and denied_reason == "unknown_tool"
    malformed, malformed_reason = admit_tool("add", (True, 2), allow_add=True, remaining_budget=1)
    assert malformed is False and malformed_reason == "malformed_arguments"
    short, short_reason = admit_tool("add", (2,), allow_add=True, remaining_budget=1)
    assert short is False and short_reason == "malformed_arguments"
    permission, permission_reason = admit_tool("add", (2, 2), allow_add=False, remaining_budget=1)
    assert permission is False and permission_reason == "permission"
    poor, poor_reason = admit_tool("add", (2, 2), allow_add=True, remaining_budget=0)
    assert poor is False and poor_reason == "unaffordable"


def test_invalid_requests_do_not_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("dispatched")

    monkeypatch.setattr("utm_lab.estimates.mock_agent_loop.execute_tool", fail)
    experiment = descriptor()
    resolved = resolve(experiment, _request())
    assert resolved["max_steps"] == 3
    assert resolved["budget"] == 3
    rejected = (
        (_request(scenario="lookup"), "scenario is unknown"),
        (_request(scenario=None), "scenario rejects explicit null"),
        (_request(allow_add=1), "allow_add requires a bool"),
        (_request(allow_add="true"), "allow_add requires a bool"),
        (_request(allow_add=None), "allow_add rejects explicit null"),
        (_request(max_steps=True), "max_steps requires an int"),
        (_request(max_steps=3.0), "max_steps requires an int"),
        (_request(max_steps=-1), "max_steps rejects a negative value"),
        (_request(max_steps=5), "step cap exceeds the declared bound"),
        (_request(max_steps=10**400), "step cap exceeds the declared bound"),
        (_request(budget=None), "budget rejects explicit null"),
        (_request(budget=-1), "budget rejects a negative value"),
        (_request(budget=5), "budget exceeds the declared bound"),
        (_request(max_steps=4, budget=2), "agent work exceeds the declared bound"),
        (_request(max_steps=2, budget=4), "trace size exceeds the declared bound"),
        (_request(max_steps=4, budget=1), "serialized agent output exceeds the declared bound"),
        ({**_request(), "tool_name": "lookup"}, "request contains an unknown parameter"),
    )
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate(payload)


def test_accepted_step_budget_and_output_boundaries() -> None:
    steps = estimate(_request(max_steps=4, budget=0))
    assert steps.stop_reason == "budget_exhausted"
    assert steps.proposal_count == 0
    budget = estimate(_request(max_steps=0, budget=4))
    assert budget.stop_reason == "step_limit"
    assert budget.remaining_budget == 4
    serial = estimate(_request(max_steps=3, budget=3))
    assert len(serial.outputs) == 8
    assert serial.stop_reason == "goal_verified"
