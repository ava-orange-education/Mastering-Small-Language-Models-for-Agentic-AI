"""Independent fixtures for bounded proposal validation."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import bounded_proposal_validation as proposals
from utm_lab.estimates.bounded_proposal_validation import estimate_proposal_validation

_STREAM = (17, 11, 12, 16)
_EVIDENCE = (
    "accepted|12|3|3|2||10,16,4,4|"
    "17:1:fail:out_of_range,not_divisible;11:2:fail:not_divisible;12:3:pass:"
)


def test_first_valid_proposal_and_both_exhaustion_reasons() -> None:
    chosen = estimate_proposal_validation(_request(_STREAM, 10, 16, 4, 4))
    assert chosen.status == "accepted"
    assert chosen.selected_value == 12
    assert chosen.attempt_index == 3
    assert chosen.attempt_count == 3
    assert chosen.rejection_count == 2
    assert chosen.attempts[0][3] == ("out_of_range", "not_divisible")
    assert chosen.attempts[1][3] == ("not_divisible",)
    assert chosen.attempts[2][2] == 1
    assert chosen.evidence == _EVIDENCE
    assert "16:" not in chosen.evidence
    limited = estimate_proposal_validation(_request(_STREAM, 10, 16, 4, 2))
    assert limited.status == "exhausted"
    assert limited.stop_reason == "attempt_limit_reached"
    assert limited.selected_value is None
    assert limited.attempt_index is None
    assert limited.attempt_count == 2
    assert limited.rejection_count == 2
    streamed = estimate_proposal_validation(_request((17, 11), 10, 16, 4, 4))
    assert streamed.stop_reason == "proposal_stream_exhausted"
    assert streamed.attempt_count == 2
    boundary = estimate_proposal_validation(_request((16,), 10, 16, 4, 4))
    zero = estimate_proposal_validation(_request((0,), -1, 1, 1, 1))
    negative = estimate_proposal_validation(_request((-8,), -10, -4, 4, 1))
    assert boundary.selected_value == 16
    assert boundary.attempt_index == 1
    assert boundary.rejection_count == 0
    assert zero.selected_value == 0
    assert type(zero.selected_value) is int
    assert negative.selected_value == -8
    coincident = estimate_proposal_validation(_request((17, 11), 10, 16, 4, 2))
    assert coincident.stop_reason == "attempt_limit_reached"
    assert coincident.attempt_count == 2
    edges = estimate_proposal_validation(_request((-10000, 10000), -10000, 10000, 1, 1))
    assert edges.selected_value == -10000
    wide = estimate_proposal_validation(_request(tuple(1 for _index in range(8)), 0, 10, 2, 8))
    assert wide.attempt_count == 8
    assert wide.stop_reason == "attempt_limit_reached"


def test_invalid_streams_fail_before_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    for values in (
        _request(_STREAM, 10, 16, 4, 4),
        _request((-10000,), -10000, 10000, 10000, 8),
        _request((0,), -10000, 10000, 1, 1),
    ):
        estimate_proposal_validation(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("proposal validation ran")

    monkeypatch.setattr(proposals, "evaluate_proposal_validation", _blocked)
    rejected = (
        _request((12, 10001), 10, 16, 4, 1),
        _request((12, True), 10, 16, 4, 4),
        _request(_STREAM, 16, 10, 4, 4),
        _request(_STREAM, 10, 16, 0, 4),
        _request(_STREAM, 10, 16, 4, 0),
        _request(_STREAM, 10, 16, 4, 9),
        _request(tuple(range(9)), 0, 8, 1, 8),
        {**_request(_STREAM, 10, 16, 4, 4), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_proposal_validation(values)
    assert calls == []


def _request(
    values: tuple[object, ...],
    minimum: object,
    maximum: object,
    divisor: object,
    attempts: object,
) -> dict[str, object]:
    return {
        "proposals": list(values),
        "min_value": minimum,
        "max_value": maximum,
        "divisor": divisor,
        "max_attempts": attempts,
    }
