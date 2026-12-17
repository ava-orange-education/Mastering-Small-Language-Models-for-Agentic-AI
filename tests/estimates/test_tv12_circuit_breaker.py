"""Independent fixtures for one scripted circuit breaker."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import circuit_breaker_simulation as simulation
from utm_lab.estimates.circuit_breaker_simulation import (
    estimate_circuit_breaker,
)


def _run(failure_threshold: int, cooldown_ticks: int, requests: list[list[object]]) -> object:
    return estimate_circuit_breaker(
        {
            "failure_threshold": failure_threshold,
            "cooldown_ticks": cooldown_ticks,
            "requests": requests,
        }
    )


def test_declared_scripts_match_admission_and_counters() -> None:
    primary = _run(
        2,
        3,
        [[0, "timeout"], [1, "timeout"], [2, "ok"], [3, "timeout"], [4, "ok"], [5, "ok"]],
    )
    assert [(event.tick, event.dispatched) for event in primary.trace] == [
        (0, 1),
        (1, 1),
        (2, 0),
        (3, 0),
        (4, 1),
        (5, 1),
    ]
    assert [event.admission for event in primary.trace] == [
        "closed",
        "closed",
        "fail_fast",
        "fail_fast",
        "probe",
        "closed",
    ]
    assert primary.trace[3].observed is None
    assert primary.trace[4].before_state == "half_open"
    assert primary.trace[4].after_state == "closed"
    assert primary.trace[4].observed == "ok"
    assert primary.dispatch_count == 4
    assert primary.fail_fast_count == 2
    assert primary.probe_count == 1
    assert primary.final_state == "closed"
    assert primary.mock_invocations == 4
    reopened = _run(
        2,
        3,
        [[0, "timeout"], [1, "timeout"], [4, "timeout"], [6, "ok"], [7, "ok"]],
    )
    assert reopened.trace[2].tick == 4
    assert reopened.trace[2].admission == "probe"
    assert reopened.trace[2].after_state == "open"
    assert reopened.trace[3].tick == 6
    assert reopened.trace[3].admission == "fail_fast"
    assert reopened.trace[3].dispatched == 0
    assert reopened.trace[3].observed is None
    assert reopened.trace[4].tick == 7
    assert reopened.trace[4].admission == "probe"
    assert reopened.trace[4].after_state == "closed"
    assert reopened.dispatch_count == 4
    assert reopened.fail_fast_count == 1
    assert reopened.probe_count == 2
    assert reopened.final_state == "closed"
    reset = _run(2, 3, [[0, "timeout"], [1, "ok"], [2, "timeout"]])
    assert [event.after_state for event in reset.trace] == ["closed", "closed", "closed"]
    assert reset.dispatch_count == 3
    assert reset.fail_fast_count == 0
    assert reset.probe_count == 0
    assert reset.final_state == "closed"


def test_malformed_scripts_fail_before_the_mock_or_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluations: list[int] = []
    reads: list[str] = []

    def _blocked(*_args: object) -> object:
        evaluations.append(1)
        raise AssertionError("evaluation ran")

    def _unread(outcome: str) -> str:
        reads.append(outcome)
        raise AssertionError("mock ran")

    monkeypatch.setattr(simulation, "evaluate_circuit_breaker", _blocked)
    monkeypatch.setattr(simulation, "read_scripted_outcome", _unread)
    rejected = (
        {"failure_threshold": True, "cooldown_ticks": 3, "requests": [[0, "ok"]]},
        {"failure_threshold": 1 / 1, "cooldown_ticks": 3, "requests": [[0, "ok"]]},
        {"failure_threshold": None, "cooldown_ticks": 3, "requests": [[0, "ok"]]},
        {"failure_threshold": 0, "cooldown_ticks": 3, "requests": [[0, "ok"]]},
        {"failure_threshold": 5, "cooldown_ticks": 3, "requests": [[0, "ok"]]},
        {"failure_threshold": 2, "cooldown_ticks": 0, "requests": [[0, "ok"]]},
        {"failure_threshold": 2, "cooldown_ticks": 9, "requests": [[0, "ok"]]},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": []},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": None},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": [[0, "ok"], [0, "timeout"]]},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": [[1, "ok"], [0, "ok"]]},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": [[True, "ok"]]},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": [[1 / 1, "ok"]]},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": [["0", "ok"]]},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": [[-1, "ok"]]},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": [[13, "ok"]]},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": [[0]]},
        {"failure_threshold": 2, "cooldown_ticks": 3, "requests": [[0, "error"]]},
        {
            "failure_threshold": 2,
            "cooldown_ticks": 3,
            "requests": [[0, "timeout"], [1, "timeout"], [2, "error"]],
        },
        {"failure_threshold": 1, "cooldown_ticks": 8, "requests": [[9, "ok"]]},
        {
            "failure_threshold": 2,
            "cooldown_ticks": 3,
            "requests": [[0, "ok"]],
            "extra": 1,
        },
        {"cooldown_ticks": 3, "requests": [[0, "ok"]]},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_circuit_breaker(values)
    assert evaluations == []
    assert reads == []
    monkeypatch.undo()
    edge = _run(4, 8, [[8, "ok"]])
    assert edge.final_state == "closed"
    width = _run(1, 1, [[tick, "ok"] for tick in range(6)])
    assert width.dispatch_count == 6
    bounded = _run(1, 4, [[12, "timeout"]])
    assert bounded.final_state == "open"
    assert bounded.trace[0].tick + 4 == 16
    with pytest.raises(ContractViolation, match="request count exceeds"):
        _run(1, 1, [[tick, "ok"] for tick in range(7)])
