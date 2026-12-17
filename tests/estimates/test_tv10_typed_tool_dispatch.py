"""Independent checks for typed tool dispatch."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.typed_tool_dispatch import (
    estimate_typed_tool_dispatch,
    execute_tool,
)


def _estimate(**overrides: object):
    raw = {"tool_name": "add_numbers", "arguments": {"a": 17, "b": 25}}
    raw.update(overrides)
    return estimate_typed_tool_dispatch(raw)


def test_tv10_add_numbers_dispatches_once_and_returns_the_sum(monkeypatch) -> None:
    seen: list[tuple[str, tuple[tuple[str, int], ...]]] = []

    def spy(tool_name: str, arguments: tuple[tuple[str, int], ...]) -> int:
        seen.append((tool_name, arguments))
        return execute_tool(tool_name, arguments)

    monkeypatch.setattr("utm_lab.estimates.typed_tool_dispatch.execute_tool", spy)
    arguments = {"a": 17, "b": 25}
    result = estimate_typed_tool_dispatch({"tool_name": "add_numbers", "arguments": arguments})
    assert arguments == {"a": 17, "b": 25}
    assert result.outcome == "verified"
    assert result.dispatch_count == 1
    assert result.mock_invocations == 1
    assert result.observation == 42
    assert seen == [("add_numbers", (("a", 17), ("b", 25)))]
    assert result.dispatched_arguments == (("a", 17), ("b", 25))
    assert result.validation_state == "valid"
    assert result.authorization_state == "admitted"


def test_tv10_invalid_add_arguments_do_not_dispatch() -> None:
    cases = (
        {"a": True, "b": 25},
        {"a": "17", "b": 25},
        {"a": 17},
        {"a": 17, "b": 25, "c": 1},
    )
    for arguments in cases:
        result = _estimate(arguments=arguments)
        assert result.outcome == "invalid_arguments"
        assert result.dispatch_count == 0
        assert result.observation is None
        assert result.authorization_state == "not_reached"
        assert result.dispatched_arguments == ()


def test_tv10_authorization_follows_schema_validation() -> None:
    denied = _estimate(
        tool_name="send_email",
        arguments={"to": "a@b.c", "subject": "hi", "body": "note"},
    )
    assert denied.outcome == "policy_denied"
    assert denied.validation_state == "valid"
    assert denied.authorization_state == "denied"
    assert denied.dispatch_count == 0
    assert denied.observation is None
    malformed = _estimate(
        tool_name="send_email",
        arguments={"to": "a@b.c", "subject": "hi"},
    )
    assert malformed.outcome == "invalid_arguments"
    assert malformed.authorization_state == "not_reached"
    assert malformed.dispatch_count == 0
    empty = _estimate(
        tool_name="send_email",
        arguments={"to": "", "subject": "hi", "body": "note"},
    )
    assert empty.outcome == "invalid_arguments"
    assert empty.authorization_state == "not_reached"


def test_tv10_unknown_names_and_outcome_precedence_are_exact() -> None:
    unknown = _estimate(tool_name="Add_numbers")
    assert unknown.outcome == "unknown_tool"
    assert unknown.validation_state == "not_reached"
    assert unknown.authorization_state == "not_reached"
    assert unknown.dispatch_count == 0
    assert unknown.observation is None
    bad_unknown = _estimate(tool_name="lookup", arguments={"a": True})
    assert bad_unknown.outcome == "unknown_tool"
    spaced = _estimate(tool_name="add_numbers ")
    assert spaced.outcome == "unknown_tool"


def test_tv10_envelope_bounds_admit_the_edge_and_reject_the_next_value() -> None:
    edge = _estimate(arguments={"a": 1000, "b": -1000})
    assert edge.outcome == "verified"
    assert edge.observation == 0
    long_name = _estimate(tool_name="n" * 16, arguments={})
    assert long_name.outcome == "unknown_tool"
    four = _estimate(arguments={"a": 1, "b": 2, "c": 3, "d": 4})
    assert four.outcome == "invalid_arguments"
    work = _estimate(tool_name="n" * 12, arguments={"a": 1, "b": 2, "c": 3, "d": 4})
    assert work.outcome == "unknown_tool"
    serial = _estimate(tool_name="n" * 15, arguments={"a": 1, "b": 2})
    assert serial.outcome == "unknown_tool"
    body = "s" * 40
    letter = _estimate(
        tool_name="send_email",
        arguments={"to": "a@b.c", "subject": "hi", "body": body},
    )
    assert letter.outcome == "policy_denied"
    rejects = (
        ({"tool_name": "n" * 17}, "tool name exceeds the declared bound"),
        ({"arguments": {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}}, "argument count exceeds the declared bound"),
        ({"arguments": {"k" * 17: 1}}, "argument key exceeds the declared bound"),
        ({"arguments": {"a": 1001, "b": 0}}, "argument magnitude exceeds the declared bound"),
        ({"arguments": {"a": 10**400, "b": 0}}, "argument magnitude exceeds the declared bound"),
        ({"arguments": {"a": -1001, "b": 0}}, "argument magnitude exceeds the declared bound"),
        (
            {"tool_name": "send_email", "arguments": {"to": "a", "subject": "b", "body": "s" * 41}},
            "argument string exceeds the declared bound",
        ),
        (
            {"tool_name": "n" * 16, "arguments": {"a": 1, "b": 2, "c": 3}},
            "tool work exceeds the declared bound",
        ),
        (
            {"tool_name": "n" * 16, "arguments": {"a": 1}},
            "serialized tool output exceeds the declared bound",
        ),
        ({"tool_name": ""}, "tool name must be nonempty"),
        ({"arguments": ["a", 1]}, "arguments requires an object"),
        ({"arguments": None}, "arguments rejects explicit null"),
        ({"arguments": {"a": 1.5}}, "argument values must be an int, bool, or string"),
        ({"tool_name": True}, "tool_name requires a string"),
    )
    for overrides, message in rejects:
        with pytest.raises(ContractViolation, match=message):
            _estimate(**overrides)
