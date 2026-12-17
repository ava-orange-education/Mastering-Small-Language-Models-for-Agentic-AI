"""Independent checks for bounded proposal repair."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.bounded_proposal_repair import estimate_bounded_proposal_repair
from utm_lab.estimates.discount_proposal_verification import estimate_discount_proposal

_BASE = {
    "base_cents": 15000,
    "discount_bps": 1500,
    "initial_proposed_cents": 12749,
    "revisions": [12748, 12750, 12751],
    "max_revisions": 2,
    "repair_budget": 2,
}


def _estimate(**overrides: object):
    raw = dict(_BASE)
    raw.update(overrides)
    return estimate_bounded_proposal_repair(raw)


def _proposals(result: object) -> list[int]:
    return [step.proposed_cents for step in result.trace]  # type: ignore[attr-defined]


def _differences(result: object) -> list[int]:
    return [step.signed_difference for step in result.trace]  # type: ignore[attr-defined]


def test_tv09_repair_accepts_the_second_revision_on_the_budget_boundary() -> None:
    checked = estimate_discount_proposal(
        {
            "base_cents": 15000,
            "discount_bps": 1500,
            "proposed_final_cents": 12749,
        }
    )
    assert checked.expected_final_cents == 12750
    assert checked.signed_difference == -1
    result = _estimate()
    assert result.expected_final_cents == 12750
    assert _proposals(result) == [12749, 12748, 12750]
    assert _differences(result) == [-1, -2, 0]
    assert result.validation_count == 3
    assert result.revisions_used == 2
    assert result.remaining_budget == 0
    assert result.goal_verified is True
    assert result.accepted_price == 12750
    assert result.stop_reason == "goal_verified"
    assert result.trace[0].consumed == 0
    assert result.trace[0].remaining_budget == 2
    assert [step.consumed for step in result.trace] == [0, 1, 1]


def test_tv09_revision_limit_stops_before_the_matching_proposal() -> None:
    result = _estimate(max_revisions=1)
    assert _proposals(result) == [12749, 12748]
    assert _differences(result) == [-1, -2]
    assert result.validation_count == 2
    assert result.revisions_used == 1
    assert result.remaining_budget == 1
    assert result.goal_verified is False
    assert result.accepted_price is None
    assert result.stop_reason == "revision_limit"
    assert all(output.output_id != "accepted_price" for output in result.outputs)


def test_tv09_initial_match_costs_nothing_and_zero_limits_stop_after_a_mismatch() -> None:
    matched = _estimate(
        initial_proposed_cents=12750,
        revisions=[12751],
        max_revisions=0,
        repair_budget=0,
    )
    assert _proposals(matched) == [12750]
    assert matched.validation_count == 1
    assert matched.revisions_used == 0
    assert matched.remaining_budget == 0
    assert matched.trace[0].consumed == 0
    assert matched.goal_verified is True
    assert matched.accepted_price == 12750
    assert matched.stop_reason == "goal_verified"
    limited = _estimate(max_revisions=0, repair_budget=2)
    assert _proposals(limited) == [12749]
    assert limited.revisions_used == 0
    assert limited.remaining_budget == 2
    assert limited.goal_verified is False
    assert limited.accepted_price is None
    assert limited.stop_reason == "revision_limit"


def test_tv09_guard_precedence_and_fresh_runs_stay_independent() -> None:
    exhausted = _estimate(repair_budget=0)
    assert exhausted.stop_reason == "budget_exhausted"
    assert exhausted.revisions_used == 0
    assert exhausted.remaining_budget == 0
    assert _proposals(exhausted) == [12749]
    empty = _estimate(revisions=[], max_revisions=2, repair_budget=2)
    assert empty.stop_reason == "script_exhausted"
    assert empty.remaining_budget == 2
    assert empty.revisions_used == 0
    first = _estimate(max_revisions=0, repair_budget=0, revisions=[])
    assert first.stop_reason == "revision_limit"
    budget_before_script = _estimate(repair_budget=0, revisions=[])
    assert budget_before_script.stop_reason == "budget_exhausted"
    repeated = _estimate(revisions=[1, 1], max_revisions=2, repair_budget=2)
    again = _estimate(revisions=[1, 1], max_revisions=2, repair_budget=2)
    assert repeated.stop_reason == "revision_limit"
    assert repeated.validation_count == 3
    assert _proposals(repeated) == _proposals(again)
    assert _differences(repeated) == _differences(again)
    assert repeated.remaining_budget == again.remaining_budget


def test_tv09_unused_revisions_are_rejected_even_when_the_initial_proposal_matches() -> None:
    cases = (
        ({"revisions": [12751, -1]}, "revisions rejects a negative value"),
        ({"revisions": [25001]}, "proposed amount exceeds the declared bound"),
        ({"revisions": [10**400]}, "proposed amount exceeds the declared bound"),
        ({"revisions": [True]}, "revisions require an int"),
        ({"revisions": [None]}, "revisions rejects explicit null"),
        (
            {"initial_proposed_cents": 9999, "base_cents": 9999, "discount_bps": 0, "revisions": [25000]},
            "signed difference exceeds the declared bound",
        ),
    )
    for overrides, message in cases:
        raw = {
            "initial_proposed_cents": 12750,
            "max_revisions": 0,
            "repair_budget": 0,
        }
        raw.update(overrides)
        with pytest.raises(ContractViolation, match=message):
            _estimate(**raw)


def test_tv09_inclusive_bounds_are_admitted_and_the_next_value_is_rejected() -> None:
    edge = _estimate(
        initial_proposed_cents=12750,
        revisions=[12750, 12750, 12750, 12750],
        max_revisions=0,
        repair_budget=0,
    )
    assert edge.validation_count == 1
    assert edge.goal_verified is True
    counted = _estimate(revisions=[1, 1], max_revisions=3, repair_budget=3)
    assert counted.revisions_used == 2
    assert counted.stop_reason == "script_exhausted"
    priced = _estimate(
        base_cents=10000,
        discount_bps=0,
        initial_proposed_cents=10000,
        revisions=[25000],
        max_revisions=0,
        repair_budget=0,
    )
    assert priced.accepted_price == 10000
    full_discount = _estimate(
        discount_bps=10000,
        initial_proposed_cents=0,
        revisions=[],
        max_revisions=0,
        repair_budget=0,
    )
    assert full_discount.expected_final_cents == 0
    assert full_discount.goal_verified is True
    rejects = (
        ({"revisions": [1, 1, 1, 1, 1]}, "script length exceeds the declared bound"),
        ({"max_revisions": 4}, "revision count exceeds the declared bound"),
        ({"repair_budget": 4}, "repair budget exceeds the declared bound"),
        ({"base_cents": 15001}, "base amount exceeds the declared bound"),
        ({"discount_bps": 10001}, "discount is outside the declared range"),
        ({"base_cents": -1}, "base_cents rejects a negative value"),
        ({"initial_proposed_cents": True}, "initial_proposed_cents requires an int"),
        ({"discount_bps": None}, "discount_bps rejects explicit null"),
        (
            {"revisions": [1, 1, 1, 1], "max_revisions": 3, "repair_budget": 2},
            "repair work exceeds the declared bound",
        ),
        (
            {"revisions": [1, 1, 1, 1], "max_revisions": 1, "repair_budget": 0},
            "trace size exceeds the declared bound",
        ),
        (
            {"revisions": [1, 1, 1], "max_revisions": 3, "repair_budget": 1},
            "serialized repair output exceeds the declared bound",
        ),
    )
    for overrides, message in rejects:
        with pytest.raises(ContractViolation, match=message):
            _estimate(**overrides)
