"""Independent fixtures for constrained synthetic policy selection."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import constrained_policy_selection as selection
from utm_lab.estimates.constrained_policy_selection import estimate_policy_selection

_ROWS = (
    ("a", 8, 10, 100, 4, True),
    ("b", 9, 9, 90, 3, True),
    ("c", 12, 11, 80, 2, True),
    ("d", 15, 5, 50, 1, False),
    ("e", 9, 10, 100, 4, True),
)


def test_reference_selection_and_independent_failures() -> None:
    chosen = estimate_policy_selection(_request(10, 100, 4, _ROWS))
    assert chosen.status == "selected"
    assert chosen.feasible_count == 3
    assert chosen.selected_id == "b"
    assert chosen.selected_utility == 9
    assert chosen.feasible_flags == (1, 1, 0, 0, 1)
    assert chosen.reason_rows[2] == ("cost_exceeded",)
    assert chosen.reason_rows[3] == ("required_gate_failed",)
    assert chosen.evidence.startswith("selected|3|b|9|")
    blocked = estimate_policy_selection(
        _request(10, 100, 4, (("d", 15, 5, 50, 1, False),))
    )
    assert blocked.selected_id is None
    assert blocked.reason_rows == (("required_gate_failed",),)
    latency = estimate_policy_selection(_request(0, 0, 0, (("p", 1, 0, 1, 0, True),)))
    risk = estimate_policy_selection(_request(0, 0, 0, (("p", 1, 0, 0, 1, True),)))
    assert latency.reason_rows == (("latency_exceeded",),)
    assert risk.reason_rows == (("risk_exceeded",),)
    many = estimate_policy_selection(_request(0, 0, 0, (("p", 1, 1, 1, 1, False),)))
    assert many.reason_rows == (
        (
            "required_gate_failed",
            "cost_exceeded",
            "latency_exceeded",
            "risk_exceeded",
        ),
    )
    negative = estimate_policy_selection(
        _request(0, 0, 0, (("early", -8, 0, 0, 0, True), ("later", -2, 0, 0, 0, True)))
    )
    assert negative.selected_id == "later"
    assert negative.selected_utility == -2
    tied = estimate_policy_selection(
        _request(1, 1, 1, (("first", 4, 0, 0, 0, True), ("second", 4, 0, 0, 0, True)))
    )
    assert tied.selected_id == "first"
    none = estimate_policy_selection(_request(10, 100, 4, (("d", 15, 0, 0, 0, False),)))
    assert none.status == "no_feasible_policy"
    assert none.selected_id is None
    assert none.selected_utility is None
    assert none.feasible_count == 0


def test_invalid_candidates_fail_before_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _request(10, 100, 4, _ROWS),
        _request(0, 0, 0, (("z", -10000, 0, 0, 0, True),)),
        _request(10000, 10000, 10000, (("z", 10000, 10000, 10000, 10000, True),)),
        _request(0, 0, 0, tuple((f"p{index}", 0, 0, 0, 0, True) for index in range(8))),
    )
    for values in admitted:
        estimate_policy_selection(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("policy selection ran")

    monkeypatch.setattr(selection, "evaluate_policy_selection", _blocked)
    winner = ("a", 9, 0, 0, 0, True)
    rejected = (
        _request(10, 100, 4, ()),
        _request(10, 100, 4, tuple((f"p{index}", 0, 0, 0, 0, True) for index in range(9))),
        _request(10, 100, 4, (winner, ("a", 1, 0, 0, 0, True))),
        _request(10, 100, 4, (("a.b", 1, 0, 0, 0, True),)),
        _request(10, 100, 4, (winner, ("b", 10001, 0, 0, 0, True))),
        _request(-1, 100, 4, _ROWS),
        _request(10, 100, 4, (("a", True, 0, 0, 0, True),)),
        _request(10, 100, 4, (("a", 1, 0, 0, 0, "true"),)),
        {"max_cost_units": 10, "max_latency_ms": 100, "max_risk_units": 4},
        {**_request(10, 100, 4, _ROWS), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_policy_selection(values)
    assert calls == []


def _request(cost: object, latency: object, risk: object, rows: object) -> dict[str, object]:
    candidates = [
        {
            "policy_id": policy_id,
            "utility_units": utility,
            "cost_units": row_cost,
            "latency_ms": row_latency,
            "risk_units": row_risk,
            "passes_required_gate": gate,
        }
        for policy_id, utility, row_cost, row_latency, row_risk, gate in rows  # type: ignore[union-attr]
    ]
    return {
        "max_cost_units": cost,
        "max_latency_ms": latency,
        "max_risk_units": risk,
        "candidates": candidates,
    }
