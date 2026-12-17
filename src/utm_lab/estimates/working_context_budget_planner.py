"""Bounded working-context budget planner.

C08-W03, pp. 198-199, is the public reference. C08-A05 and Figure 8.5, p. 198,
are illustrative context. The greedy selection policy is supplementary.
Token costs are caller-supplied. The plan makes no optimality claim.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictInt

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import PLANNER_EXPERIMENT_ID, PLANNER_PARAMETER_KEYS

_FEASIBLE = "feasible"
_OVER = "required_over_budget"
_MAX_ITEMS = 6
_MAX_ID = 60
_MAX_PRIORITY = 9
_MAX_ITEM_COST = 5
_MAX_CAPACITY = 14
_MAX_RESERVE = 14
_MAX_AGGREGATE = 15
_MAX_WORK = 33
_MAX_SERIAL = 34
_TABLE_ROW_LIMIT = 64
_STATUS_CODES = {_FEASIBLE: 1, _OVER: 2}
_RECORDED_ASSUMPTIONS = (
    "C08-W03 is pages 198-199. C08-A05 and Figure 8.5 are page 198 and are illustrative context.",
    "The greedy selection policy is supplementary.",
    "Token costs are caller-supplied. item_budget = C - G - H, and G + H must not exceed C.",
    "Required items are included first. Optional items use descending priority, then earliest input position.",
    "An optional item is selected only when its full cost fits. Otherwise it is skipped.",
    "Selected and omitted optional ids stay in original input order. No optimality claim is made.",
    "Status 1 is feasible and status 2 is required_over_budget. A deficit is required_cost - item_budget.",
    (
        "Bounds: items 6; id 60; priority 9; item cost 5; capacity 14; aggregate cost 15; "
        "work 2*items + capacity + generation + overhead + required at most 33; "
        "serialized cells 3*items + capacity + required at most 34."
    ),
)


class WorkingContextPlan(BaseModel):
    """Exact item budget and, when feasible, one greedy selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    capacity: StrictInt
    generation_reserve: StrictInt
    overhead: StrictInt
    items: tuple[tuple[StrictInt, StrictInt, StrictInt], ...]
    required: tuple[StrictInt, ...]
    status: str
    item_budget: StrictInt
    required_cost: StrictInt
    deficit: StrictInt
    selected: tuple[StrictInt, ...] | None = None
    omitted_optional: tuple[StrictInt, ...] | None = None
    used: StrictInt | None = None
    remaining: StrictInt | None = None
    outputs: tuple[OutputValue, ...]


def resolve_working_context(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate reservations and item records before a plan is built."""
    unknown = set(supplied) - set(PLANNER_PARAMETER_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    capacity = _cap(supplied, "capacity", _MAX_CAPACITY, "capacity exceeds the declared bound")
    generation = _cap(
        supplied,
        "generation_reserve",
        _MAX_RESERVE,
        "generation reserve exceeds the declared bound",
    )
    overhead = _cap(supplied, "overhead", _MAX_RESERVE, "overhead exceeds the declared bound")
    if generation + overhead > capacity:
        raise ContractViolation("INVALID_PARAMETER", "reservation exceeds capacity")
    items = _items(supplied)
    required = _required(supplied, items)
    if sum(record[1] for record in items) > _MAX_AGGREGATE:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "aggregate token cost exceeds the declared bound",
        )
    _resource_bounds(len(items), capacity, generation, overhead, len(required))
    return _checked(
        experiment,
        {
            "capacity": capacity,
            "generation_reserve": generation,
            "overhead": overhead,
            "items": items,
            "required": required,
        },
    )


def estimate_working_context(raw: Mapping[str, Any] | None = None) -> WorkingContextPlan:
    """Validate one planner request and build a fresh greedy plan."""
    experiment = _descriptor()
    resolved = resolve_working_context(experiment, {} if raw is None else raw)
    return _estimate(resolved)


def _estimate(resolved: Mapping[str, Any]) -> WorkingContextPlan:
    capacity = resolved["capacity"]
    generation = resolved["generation_reserve"]
    overhead = resolved["overhead"]
    items = tuple(tuple(record) for record in resolved["items"])
    required = tuple(resolved["required"])
    planned = _plan(capacity, generation, overhead, items, required)
    return WorkingContextPlan(
        capacity=capacity,
        generation_reserve=generation,
        overhead=overhead,
        items=items,
        required=required,
        status=planned[0],
        item_budget=planned[1],
        required_cost=planned[2],
        deficit=planned[3],
        selected=planned[4],
        omitted_optional=planned[5],
        used=planned[6],
        remaining=planned[7],
        outputs=_outputs(*planned),
    )


def _plan(
    capacity: int,
    generation: int,
    overhead: int,
    items: Sequence[tuple[int, int, int]],
    required: Sequence[int],
) -> tuple[Any, ...]:
    item_budget = capacity - generation - overhead
    required_ids = set(required)
    costs = {record[0]: record[1] for record in items}
    required_cost = sum(costs[item_id] for item_id in required)
    if required_cost > item_budget:
        return (
            _OVER,
            item_budget,
            required_cost,
            required_cost - item_budget,
            None,
            None,
            None,
            None,
        )
    remaining = item_budget - required_cost
    optionals = [
        (index, record)
        for index, record in enumerate(items)
        if record[0] not in required_ids
    ]
    ranked = sorted(optionals, key=lambda pair: (-pair[1][2], pair[0]))
    chosen = set(required_ids)
    for _index, record in ranked:
        if record[1] <= remaining:
            chosen.add(record[0])
            remaining -= record[1]
    selected = tuple(record[0] for record in items if record[0] in chosen)
    omitted = tuple(
        record[0] for record in items if record[0] not in chosen and record[0] not in required_ids
    )
    used = item_budget - remaining
    return (_FEASIBLE, item_budget, required_cost, 0, selected, omitted, used, remaining)


def _resource_bounds(
    item_count: int,
    capacity: int,
    generation: int,
    overhead: int,
    required_count: int,
) -> None:
    work = 2 * item_count + capacity + generation + overhead + required_count
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "planner work exceeds the declared bound")
    serial = 3 * item_count + capacity + required_count
    if serial > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized planner output exceeds the declared bound",
        )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == PLANNER_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged working-context descriptor is missing")


def _checked(experiment: ExperimentDescriptor, values: Mapping[str, Any]) -> dict[str, Any]:
    resolved = resolve_parameters(
        experiment.parameter_specs,
        values,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )
    return validate_resolved_parameters(
        experiment.parameter_specs,
        resolved,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )


def _items(supplied: Mapping[str, Any]) -> tuple[tuple[int, int, int], ...]:
    if "items" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "items is required")
    value = supplied["items"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "items rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "items requires a matrix")
    if len(value) > _MAX_ITEMS:
        raise ContractViolation("INVALID_PARAMETER", "item count exceeds the declared bound")
    parsed: list[tuple[int, int, int]] = []
    seen: set[int] = set()
    for record in value:
        parsed.append(_record(record))
        item_id = parsed[-1][0]
        if item_id in seen:
            raise ContractViolation("INVALID_PARAMETER", "item ids must be unique")
        seen.add(item_id)
    return tuple(parsed)


def _record(record: Any) -> tuple[int, int, int]:
    if record is None:
        raise ContractViolation("INVALID_PARAMETER", "items rejects explicit null")
    if isinstance(record, (str, bytes)) or not isinstance(record, (list, tuple)):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "item records must contain id, cost, and priority",
        )
    if len(record) != 3:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "item records must contain id, cost, and priority",
        )
    item_id = _field(record[0], "item id")
    cost = _field(record[1], "item cost")
    priority = _field(record[2], "item priority")
    if item_id < 0:
        raise ContractViolation("INVALID_PARAMETER", "item id rejects a negative value")
    if item_id > _MAX_ID:
        raise ContractViolation("INVALID_PARAMETER", "item id exceeds the declared bound")
    if cost <= 0:
        raise ContractViolation("INVALID_PARAMETER", "item cost must be positive")
    if cost > _MAX_ITEM_COST:
        raise ContractViolation("INVALID_PARAMETER", "item cost exceeds the declared bound")
    if priority < 0:
        raise ContractViolation("INVALID_PARAMETER", "item priority rejects a negative value")
    if priority > _MAX_PRIORITY:
        raise ContractViolation("INVALID_PARAMETER", "item priority exceeds the declared bound")
    return (item_id, cost, priority)


def _required(
    supplied: Mapping[str, Any],
    items: Sequence[tuple[int, int, int]],
) -> tuple[int, ...]:
    if "required" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "required is required")
    value = supplied["required"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "required rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "required requires a list")
    if len(value) > _MAX_ITEMS:
        raise ContractViolation("INVALID_PARAMETER", "required count exceeds the declared bound")
    known = {record[0] for record in items}
    parsed: list[int] = []
    seen: set[int] = set()
    for item_id in value:
        checked = _field(item_id, "required id")
        if checked < 0:
            raise ContractViolation("INVALID_PARAMETER", "required id rejects a negative value")
        if checked > _MAX_ID:
            raise ContractViolation("INVALID_PARAMETER", "required id exceeds the declared bound")
        if checked in seen:
            raise ContractViolation("INVALID_PARAMETER", "required ids must be unique")
        if checked not in known:
            raise ContractViolation("INVALID_PARAMETER", "required id is unknown")
        seen.add(checked)
        parsed.append(checked)
    return tuple(parsed)


def _field(value: Any, label: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{label} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{label} requires an int")
    return value


def _cap(supplied: Mapping[str, Any], key: str, cap: int, over_message: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a negative value")
    if value > cap:
        raise ContractViolation("INVALID_PARAMETER", over_message)
    return value


def _outputs(
    status: str,
    item_budget: int,
    required_cost: int,
    deficit: int,
    selected: Sequence[int] | None,
    omitted: Sequence[int] | None,
    used: int | None,
    remaining: int | None,
) -> tuple[OutputValue, ...]:
    outputs = [
        _count("status", _STATUS_CODES[status]),
        _count("item_budget", item_budget),
        _count("required_cost", required_cost),
        _count("deficit", deficit),
    ]
    if selected is None or omitted is None or used is None or remaining is None:
        return tuple(outputs)
    outputs.extend(
        (
            _id_table("selected", selected),
            _id_table("omitted_optional", omitted),
            _count("used", used),
            _count("remaining", remaining),
        )
    )
    return tuple(outputs)


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _id_table(output_id: str, item_ids: Sequence[int]) -> OutputValue:
    rows = tuple(
        (ScalarValue(state="finite", value=item_id, unit="count"),) for item_id in item_ids
    )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=("item_id",),
            columns=(ColumnSpec(column_id="item_id", value_type="int", unit="count"),),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )
