"""Independent fixtures for the hardware cost tradeoff."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import hardware_cost_tradeoff as tradeoff
from utm_lab.estimates.hardware_cost_tradeoff import estimate_hardware_tradeoff

_WEIGHTS = {"latency": 5000, "energy": 2000, "memory": 2000, "reliability_penalty": 1000}
_DESIGNS = (
    ("A", (100, 40, 30, 12), True),
    ("B", (80, 52, 34, 10), True),
    ("C", (90, 60, 40, 12), True),
)
_EVIDENCE = (
    "selected|B|582000|58.2|A,B|"
    "652000;582000;662000|65.2;58.2;66.2|"
    "500000,80000,60000,12000;400000,104000,68000,10000;450000,120000,80000,12000"
)


def test_frontier_prefers_the_smaller_exact_score() -> None:
    chosen = estimate_hardware_tradeoff(_request(_WEIGHTS, _DESIGNS))
    assert chosen.numerators == (652000, 582000, 662000)
    assert chosen.objectives == (65.2, 58.2, 66.2)
    assert chosen.terms[0] == (500000, 80000, 60000, 12000)
    assert chosen.frontier_ids == ("A", "B")
    assert chosen.selected_id == "B"
    assert chosen.selected_objective == 58.2
    assert chosen.evidence == _EVIDENCE
    excluded = (*_DESIGNS, ("Z", (0, 0, 0, 0), False))
    with_zero = estimate_hardware_tradeoff(_request(_WEIGHTS, excluded))
    assert with_zero.objectives[-1] == 0.0
    assert type(with_zero.objectives[-1]) is float
    assert with_zero.frontier_ids == ("A", "B")
    assert with_zero.selected_id == "B"
    identical = estimate_hardware_tradeoff(
        _request(
            _even(),
            (("A", (10, 10, 10, 10), True), ("B", (10, 10, 10, 10), True)),
        )
    )
    assert identical.frontier_ids == ("A", "B")
    assert identical.selected_id == "A"
    incomparable = estimate_hardware_tradeoff(
        _request(_even(), (("P", (0, 10, 10, 0), True), ("Q", (10, 0, 0, 10), True)))
    )
    assert incomparable.numerators == (50000, 50000)
    assert incomparable.frontier_ids == ("P", "Q")
    assert incomparable.selected_id == "P"
    dominated = estimate_hardware_tradeoff(
        _request(
            {"latency": 10000, "energy": 0, "memory": 0, "reliability_penalty": 0},
            (("A", (10, 50, 50, 50), True), ("B", (10, 0, 0, 0), True)),
        )
    )
    assert dominated.numerators == (100000, 100000)
    assert dominated.frontier_ids == ("B",)
    assert dominated.selected_id == "B"
    none = estimate_hardware_tradeoff(
        _request(_WEIGHTS, (("A", (0, 0, 0, 0), False), ("B", (1, 1, 1, 1), False)))
    )
    assert none.status == "no_admissible_design"
    assert none.frontier_ids == ()
    assert none.selected_id is None
    assert none.selected_objective is None
    bounded = estimate_hardware_tradeoff(
        _request(
            {"latency": 10000, "energy": 0, "memory": 0, "reliability_penalty": 0},
            tuple((("a" * 16) if index == 0 else f"d{index}", (0, 100, 0, 100), True) for index in range(8)),
        )
    )
    assert bounded.design_ids[0] == "a" * 16
    assert bounded.selected_id == "a" * 16
    assert bounded.objectives[0] == 0.0


def test_invalid_designs_fail_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    for values in (
        _request(_WEIGHTS, _DESIGNS),
        _request({"reliability_penalty": 1000, "memory": 2000, "energy": 2000, "latency": 5000}, _DESIGNS),
        _request({"latency": 0, "energy": 0, "memory": 0, "reliability_penalty": 10000}, (("A", (0, 0, 0, 100), True),)),
    ):
        estimate_hardware_tradeoff(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("hardware tradeoff ran")

    monkeypatch.setattr(tradeoff, "evaluate_hardware_tradeoff", _blocked)
    low = dict(_WEIGHTS)
    low["latency"] = 4999
    high = dict(_WEIGHTS)
    high["latency"] = 5001
    rejected = (
        _request(low, _DESIGNS),
        _request(high, _DESIGNS),
        _request(_WEIGHTS, (_DESIGNS[0], ("Z", (101, 0, 0, 0), False))),
        _request(_WEIGHTS, (_DESIGNS[0], ("Z", (True, 0, 0, 0), False))),
        _request(_WEIGHTS, (("A", (0, 0, 0, 0), True), ("A", (1, 1, 1, 1), True))),
        _request(_WEIGHTS, (("a.b", (0, 0, 0, 0), True),)),
        _request(_WEIGHTS, tuple((f"d{index}", (0, 0, 0, 0), True) for index in range(9))),
        {**_request(_WEIGHTS, _DESIGNS), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_hardware_tradeoff(values)
    assert calls == []


def _even() -> dict[str, int]:
    return {"latency": 2500, "energy": 2500, "memory": 2500, "reliability_penalty": 2500}


def _request(
    weights: dict[str, object],
    designs: tuple[tuple[object, tuple[object, object, object, object], object], ...],
) -> dict[str, object]:
    return {
        "weights_bps": weights,
        "designs": [
            {
                "design_id": design,
                "latency": penalties[0],
                "energy": penalties[1],
                "memory": penalties[2],
                "reliability_penalty": penalties[3],
                "admissible": admissible,
            }
            for design, penalties, admissible in designs
        ],
    }
