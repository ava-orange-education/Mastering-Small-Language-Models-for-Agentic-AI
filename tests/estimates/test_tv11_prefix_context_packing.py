"""Independent fixtures for budgeted prefix context packing."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import prefix_context_packing as packing
from utm_lab.estimates.prefix_context_packing import estimate_prefix_packing


def _raw(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "total_budget": 16,
        "generation_reserve": 4,
        "mandatory_prompt_cost": 5,
        "evidence_ids": ["A", "B", "C"],
        "evidence_costs": [4, 5, 2],
    }
    values.update(overrides)
    return values


def test_first_overflow_omits_a_later_item_that_would_fit() -> None:
    result = estimate_prefix_packing(_raw())
    assert result.prompt_limit == 12
    assert result.selected_ids == ("A",)
    assert result.omitted_ids == ("B", "C")
    assert result.first_overflow_id == "B"
    assert result.evidence_cost == 4
    assert result.used_prompt_cost == 9
    assert result.unused_prompt_capacity == 3
    assert result.generation_reserve == 4
    assert result.used_prompt_cost + result.generation_reserve <= result.total_budget
    assert result.mandatory_prompt_cost + 2 <= result.prompt_limit


def test_exact_fit_empty_input_and_immediate_overflow() -> None:
    exact = estimate_prefix_packing(
        _raw(
            total_budget=15,
            generation_reserve=3,
            evidence_ids=["A", "B"],
            evidence_costs=[4, 3],
        )
    )
    assert exact.prompt_limit == 12
    assert exact.selected_ids == ("A", "B")
    assert exact.omitted_ids == ()
    assert exact.first_overflow_id is None
    assert (exact.evidence_cost, exact.used_prompt_cost, exact.unused_prompt_capacity) == (7, 12, 0)
    assert exact.used_prompt_cost + exact.generation_reserve == exact.total_budget
    empty = estimate_prefix_packing(_raw(evidence_ids=[], evidence_costs=[]))
    assert empty.selected_ids == () and empty.omitted_ids == ()
    assert empty.first_overflow_id is None
    assert (empty.used_prompt_cost, empty.evidence_cost, empty.unused_prompt_capacity) == (5, 0, 7)
    equal = estimate_prefix_packing(
        _raw(mandatory_prompt_cost=12, evidence_ids=[], evidence_costs=[])
    )
    assert equal.used_prompt_cost == equal.prompt_limit == 12
    assert equal.unused_prompt_capacity == 0
    blocked = estimate_prefix_packing(_raw(evidence_ids=["A", "C"], evidence_costs=[8, 1]))
    assert blocked.selected_ids == ()
    assert blocked.omitted_ids == ("A", "C")
    assert blocked.first_overflow_id == "A"
    assert blocked.evidence_cost == 0
    assert blocked.used_prompt_cost == 5


def test_bounds_admit_the_boundary_and_reject_before_packing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(packing, "pack_prefix", lambda *_args: calls.append(1))
    rejected = (
        _raw(mandatory_prompt_cost=13),
        _raw(evidence_ids=["A", "B"], evidence_costs=[4, 17]),
        _raw(evidence_ids=["A", "A"], evidence_costs=[4, 1]),
        _raw(evidence_costs=[4, True, 2]),
        _raw(evidence_costs=[4, 5.0, 2]),
        _raw(evidence_ids=["A", "", "C"]),
        _raw(total_budget=0),
        _raw(total_budget=True),
        _raw(generation_reserve=16),
        _raw(generation_reserve=-1),
        _raw(mandatory_prompt_cost=-1),
        _raw(total_budget=None),
        _raw(total_budget=33),
        _raw(evidence_ids=list("abcde"), evidence_costs=[1, 1, 1, 1, 1]),
        _raw(evidence_ids=["abcdefghi"], evidence_costs=[1]),
        _raw(evidence_ids=["A"], evidence_costs=[17]),
        _raw(
            total_budget=16,
            generation_reserve=0,
            mandatory_prompt_cost=5,
            evidence_ids=list("abcd"),
            evidence_costs=[8, 8, 8, 8],
        ),
        _raw(
            total_budget=32,
            generation_reserve=0,
            mandatory_prompt_cost=0,
            evidence_ids=list("abcd"),
            evidence_costs=[8, 8, 8, 8],
        ),
        _raw(
            total_budget=8,
            generation_reserve=0,
            mandatory_prompt_cost=0,
            evidence_ids=["aaaaa", "bbbbb", "ccccc", "ddddd"],
            evidence_costs=[1, 1, 1, 1],
        ),
        {**_raw(), "retry": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_prefix_packing(values)
    assert calls == []
    monkeypatch.undo()
    budget = estimate_prefix_packing(
        _raw(
            total_budget=32,
            generation_reserve=0,
            mandatory_prompt_cost=0,
            evidence_ids=[],
            evidence_costs=[],
        )
    )
    counted = estimate_prefix_packing(
        _raw(
            total_budget=8,
            generation_reserve=0,
            mandatory_prompt_cost=0,
            evidence_ids=list("abcd"),
            evidence_costs=[1, 1, 1, 1],
        )
    )
    named = estimate_prefix_packing(
        _raw(
            total_budget=8,
            generation_reserve=0,
            mandatory_prompt_cost=0,
            evidence_ids=["abcdefgh"],
            evidence_costs=[1],
        )
    )
    priced = estimate_prefix_packing(
        _raw(
            total_budget=20,
            generation_reserve=0,
            mandatory_prompt_cost=0,
            evidence_ids=["A"],
            evidence_costs=[16],
        )
    )
    aggregate = estimate_prefix_packing(
        _raw(
            total_budget=16,
            generation_reserve=0,
            mandatory_prompt_cost=4,
            evidence_ids=list("abcd"),
            evidence_costs=[8, 8, 8, 8],
        )
    )
    worked = estimate_prefix_packing(
        _raw(
            total_budget=32,
            generation_reserve=0,
            mandatory_prompt_cost=0,
            evidence_ids=list("abcd"),
            evidence_costs=[7, 7, 7, 7],
        )
    )
    serialized = estimate_prefix_packing(
        _raw(
            total_budget=8,
            generation_reserve=0,
            mandatory_prompt_cost=0,
            evidence_ids=["aaaa", "bbbb", "cccc", "dddd"],
            evidence_costs=[1, 1, 1, 1],
        )
    )
    assert budget.total_budget == 32 and budget.used_prompt_cost == 0
    assert counted.selected_ids == ("a", "b", "c", "d")
    assert len(named.evidence_ids[0]) == 8
    assert priced.selected_ids == ("A",) and priced.evidence_cost == 16
    assert aggregate.mandatory_prompt_cost + sum(aggregate.evidence_costs) == 36
    assert (
        worked.total_budget
        + worked.generation_reserve
        + worked.mandatory_prompt_cost
        + sum(worked.evidence_costs)
        == 60
    )
    assert len(serialized.evidence_ids) + sum(len(item) for item in serialized.evidence_ids) == 20
    assert estimate_prefix_packing(_raw()) == estimate_prefix_packing(_raw())
