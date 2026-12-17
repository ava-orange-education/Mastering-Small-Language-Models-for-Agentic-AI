"""Working-context greedy selection, deficit, and declared resource bounds."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.working_context_budget_planner import (
    _descriptor as descriptor,
)
from utm_lab.estimates.working_context_budget_planner import (
    estimate_working_context as estimate,
)
from utm_lab.estimates.working_context_budget_planner import (
    resolve_working_context as resolve,
)

_ITEMS = [
    [10, 3, 0],
    [20, 2, 0],
    [30, 5, 9],
    [40, 3, 5],
    [50, 1, 5],
    [60, 1, 1],
]


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "capacity": 14,
        "generation_reserve": 3,
        "overhead": 2,
        "items": [list(record) for record in _ITEMS],
        "required": [10, 20],
    }
    payload.update(overrides)
    return payload


def test_fixture_fills_the_item_budget_without_the_unaffordable_optional() -> None:
    result = estimate(_request())
    assert result.item_budget == 9
    assert result.required_cost == 5
    assert result.selected == (10, 20, 40, 50)
    assert result.omitted_optional == (30, 60)
    assert result.used == 9
    assert result.remaining == 0
    assert result.deficit == 0
    assert result.status == "feasible"
    assert result.overhead + result.generation_reserve + result.used <= result.capacity


def test_required_over_budget_returns_no_selection() -> None:
    result = estimate(_request(capacity=9))
    assert result.item_budget == 4
    assert result.required_cost == 5
    assert result.deficit == 1
    assert result.status == "required_over_budget"
    assert result.selected is None
    assert result.omitted_optional is None
    assert result.used is None
    assert result.remaining is None
    assert [item.output_id for item in result.outputs] == [
        "status",
        "item_budget",
        "required_cost",
        "deficit",
    ]


def test_exact_fits_ties_skip_and_input_order() -> None:
    required_exact = estimate(
        _request(
            capacity=7,
            generation_reserve=0,
            overhead=2,
            items=[[10, 3, 0], [20, 2, 0], [30, 5, 9]],
            required=[20, 10],
        )
    )
    assert required_exact.selected == (10, 20)
    assert required_exact.omitted_optional == (30,)
    assert required_exact.used == 5
    assert required_exact.remaining == 0
    optional_exact = estimate(
        _request(
            capacity=4,
            generation_reserve=0,
            overhead=0,
            items=[[1, 3, 1], [2, 1, 2]],
            required=[],
        )
    )
    assert optional_exact.selected == (1, 2)
    assert optional_exact.used == 4
    assert optional_exact.remaining == 0
    tie = estimate(
        _request(
            capacity=2,
            generation_reserve=0,
            overhead=0,
            items=[[50, 2, 7], [10, 2, 7]],
            required=[],
        )
    )
    assert tie.selected == (50,)
    assert tie.omitted_optional == (10,)
    skipped = estimate(
        _request(
            capacity=3,
            generation_reserve=0,
            overhead=0,
            items=[[30, 5, 9], [60, 1, 1]],
            required=[],
        )
    )
    assert skipped.selected == (60,)
    assert skipped.omitted_optional == (30,)
    ordered = estimate(
        _request(
            items=[[60, 1, 1], [10, 3, 0], [40, 1, 9], [20, 2, 0]],
            required=[20, 10],
        )
    )
    assert ordered.selected == (60, 10, 40, 20)
    assert ordered.omitted_optional == ()


def test_zero_budget_and_empty_collection() -> None:
    empty_budget = estimate(
        _request(
            capacity=2,
            generation_reserve=1,
            overhead=1,
            items=[[10, 1, 5], [20, 1, 1]],
            required=[],
        )
    )
    assert empty_budget.status == "feasible"
    assert empty_budget.item_budget == 0
    assert empty_budget.selected == ()
    assert empty_budget.omitted_optional == (10, 20)
    assert empty_budget.used == 0
    assert empty_budget.remaining == 0
    blocked = estimate(
        _request(
            capacity=2,
            generation_reserve=1,
            overhead=1,
            items=[[10, 1, 5]],
            required=[10],
        )
    )
    assert blocked.status == "required_over_budget"
    assert blocked.deficit == 1
    assert blocked.selected is None
    vacant = estimate(
        _request(capacity=14, generation_reserve=3, overhead=2, items=[], required=[])
    )
    assert vacant.status == "feasible"
    assert vacant.item_budget == 9
    assert vacant.required_cost == 0
    assert vacant.selected == ()
    assert vacant.omitted_optional == ()
    assert vacant.used == 0
    assert vacant.remaining == 9
    zero = estimate(_request(capacity=0, generation_reserve=0, overhead=0, items=[], required=[]))
    assert zero.item_budget == 0
    assert zero.status == "feasible"
    assert zero.selected == ()
    assert zero.remaining == 0


def test_runs_are_independent_and_do_not_mutate_the_request() -> None:
    payload = _request()
    first = estimate(payload)
    payload["items"][0][1] = 1
    payload["required"].append(30)
    second = estimate(_request())
    assert first == second
    assert first.selected == (10, 20, 40, 50)


def test_invalid_requests_and_resource_boundaries() -> None:
    experiment = descriptor()
    admitted = resolve(experiment, _request())
    assert admitted["capacity"] == 14
    assert admitted["required"] == (10, 20)
    rejected = {
        "item count exceeds the declared bound": _request(
            items=[[index, 1, 0] for index in range(1, 8)],
            required=[],
        ),
        "item id exceeds the declared bound": _request(
            items=[[61, 1, 0]],
            required=[],
            capacity=1,
            generation_reserve=0,
            overhead=0,
        ),
        "item priority exceeds the declared bound": _request(
            items=[[1, 1, 10]],
            required=[],
            capacity=1,
            generation_reserve=0,
            overhead=0,
        ),
        "item cost exceeds the declared bound": _request(
            items=[[1, 6, 0]],
            required=[],
            capacity=6,
            generation_reserve=0,
            overhead=0,
        ),
        "capacity exceeds the declared bound": _request(capacity=15, items=[], required=[]),
        "aggregate token cost exceeds the declared bound": _request(
            capacity=14,
            generation_reserve=0,
            overhead=0,
            items=[[1, 5, 0], [2, 5, 0], [3, 5, 0], [4, 1, 0]],
            required=[],
        ),
        "planner work exceeds the declared bound": _request(generation_reserve=4),
        "serialized planner output exceeds the declared bound": _request(
            capacity=14,
            generation_reserve=0,
            overhead=0,
            items=[[index, 1, 0] for index in range(1, 7)],
            required=[1, 2, 3, 4, 5, 6],
        ),
        "reservation exceeds capacity": _request(capacity=4),
        "item ids must be unique": _request(items=[[10, 1, 0], [10, 1, 0]], required=[]),
        "required ids must be unique": _request(required=[10, 10]),
        "required id is unknown": _request(required=[7]),
        "item records must contain id, cost, and priority": _request(items=[[10, 3]]),
        "item cost must be positive": _request(items=[[1, 0, 0]], required=[]),
        "capacity requires an int": _request(capacity=True),
        "capacity rejects explicit null": _request(capacity=None),
        "capacity rejects a negative value": _request(capacity=-1),
        "generation_reserve requires an int": _request(generation_reserve="3"),
        "required requires a list": _request(required="10"),
        "required id requires an int": _request(required=[True]),
        "items rejects explicit null": _request(items=None),
        "request contains an unknown parameter": _request(extra=1),
        "required count exceeds the declared bound": _request(
            items=[[1, 1, 0]],
            required=[1, 2, 3, 4, 5, 6, 7],
        ),
    }
    with pytest.raises(ContractViolation, match="capacity requires an int"):
        resolve(experiment, _request(capacity=14.0))
    with pytest.raises(ContractViolation, match="capacity exceeds the declared bound"):
        resolve(experiment, _request(capacity=10**400))
    for message, payload in rejected.items():
        with pytest.raises(ContractViolation, match=message):
            resolve(experiment, payload)
