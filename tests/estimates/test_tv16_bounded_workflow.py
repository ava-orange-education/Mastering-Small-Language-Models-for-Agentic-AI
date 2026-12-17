"""Independent fixtures for one bounded four-stage workflow."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import bounded_workflow_simulation as workflow
from utm_lab.estimates.bounded_workflow_simulation import estimate_bounded_workflow

_DURATIONS = (2, 3, 4, 1)


def test_reference_trace_and_guard_order() -> None:
    completed = estimate_bounded_workflow(_request(10, 5, 5, _DURATIONS))
    assert completed.status == "completed"
    assert completed.elapsed_ticks == 10
    assert completed.spent_budget == 5
    assert completed.remaining_budget == 0
    assert completed.failure_stage is None
    assert completed.failure_reason is None
    assert completed.trace == (
        ("planning", 0, 2, "succeeded"),
        ("retrieval", 2, 5, "succeeded"),
        ("execution", 5, 9, "succeeded"),
        ("validation", 9, 10, "succeeded"),
    )
    assert completed.evidence.startswith("completed|10|5|0|||")
    deadline = estimate_bounded_workflow(_request(8, 5, 5, _DURATIONS))
    assert deadline.status == "escalated"
    assert deadline.elapsed_ticks == 5
    assert deadline.spent_budget == 0
    assert deadline.remaining_budget == 5
    assert deadline.failure_stage == "execution"
    assert deadline.failure_reason == "deadline_exceeded"
    assert len(deadline.trace) == 2
    budget = estimate_bounded_workflow(_request(10, 4, 5, _DURATIONS))
    assert budget.failure_stage == "execution"
    assert budget.failure_reason == "budget_exceeded"
    assert budget.elapsed_ticks == 5
    assert budget.spent_budget == 0
    assert budget.remaining_budget == 4
    late = estimate_bounded_workflow(_request(9, 5, 5, _DURATIONS))
    assert late.failure_stage == "validation"
    assert late.failure_reason == "deadline_exceeded"
    assert late.elapsed_ticks == 9
    assert late.spent_budget == 5
    assert late.remaining_budget == 0
    assert [item[0] for item in late.trace] == ["planning", "retrieval", "execution"]
    failed = estimate_bounded_workflow(_request(10, 5, 5, _DURATIONS, (True, True, False, True)))
    assert failed.status == "stage_failed"
    assert failed.elapsed_ticks == 9
    assert failed.spent_budget == 5
    assert failed.remaining_budget == 0
    assert failed.failure_stage == "execution"
    assert failed.trace[-1] == ("execution", 5, 9, "stage_failed")
    planning = estimate_bounded_workflow(_request(10, 5, 5, _DURATIONS, (False, True, True, True)))
    assert planning.status == "stage_failed"
    assert planning.trace == (("planning", 0, 2, "stage_failed"),)
    assert planning.spent_budget == 0
    validation = estimate_bounded_workflow(_request(10, 5, 5, _DURATIONS, (True, True, True, False)))
    assert validation.status == "validation_failed"
    assert validation.elapsed_ticks == 10
    assert validation.spent_budget == 5
    assert validation.trace[-1] == ("validation", 9, 10, "validation_failed")
    both = estimate_bounded_workflow(_request(8, 4, 5, _DURATIONS))
    assert both.failure_reason == "deadline_exceeded"
    assert both.spent_budget == 0
    quiet = estimate_bounded_workflow(_request(0, 0, 0, (0, 0, 0, 0)))
    assert quiet.status == "completed"
    assert quiet.elapsed_ticks == 0
    assert quiet.spent_budget == 0
    assert quiet.remaining_budget == 0
    assert quiet.trace == tuple((name, 0, 0, "succeeded") for name in ("planning", "retrieval", "execution", "validation"))
    repeated = estimate_bounded_workflow(_request(10, 5, 5, _DURATIONS))
    assert repeated == completed


def test_invalid_fixtures_fail_before_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _request(10, 5, 5, _DURATIONS),
        _request(0, 0, 0, (0, 0, 0, 0)),
        _request(10000, 10000, 10000, (10000, 10000, 10000, 10000)),
    )
    for values in admitted:
        estimate_bounded_workflow(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("workflow simulation ran")

    monkeypatch.setattr(workflow, "evaluate_bounded_workflow", _blocked)
    skipped = _request(0, 5, 5, (1, 10001, 0, 0))
    rejected = (
        _request(10, 5, 5, (2, 3, 4)),
        _request(10, 5, 5, (2, 3, 4, 1, 1)),
        skipped,
        _request(10, 5, 5, (True, 3, 4, 1)),
        {**_request(10, 5, 5, _DURATIONS), "note": 1},
        {"execution_budget": 5, "execution_cost": 5, "stages": []},
        {**_request(10, 5, 5, _DURATIONS), "stage_count": 3},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_bounded_workflow(values)
    assert calls == []


def _request(
    deadline: object,
    budget: object,
    cost: object,
    durations: tuple[object, ...],
    flags: tuple[object, ...] | None = None,
) -> dict[str, object]:
    chosen = tuple(True for _duration in durations) if flags is None else flags
    return {
        "deadline_ticks": deadline,
        "execution_budget": budget,
        "execution_cost": cost,
        "stages": [
            {"duration_ticks": duration, "success": flag}
            for duration, flag in zip(durations, chosen, strict=True)
        ],
    }
