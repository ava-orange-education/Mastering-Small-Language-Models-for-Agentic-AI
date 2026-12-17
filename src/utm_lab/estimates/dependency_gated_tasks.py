"""Dependency-gated task simulation over one fixed in-memory mock.

C09-A07, Chapter 9 section 4, pp. 220-221, is the public reference. The visit
order is fixed before any dispatch: among ready tasks, choose the earliest
declared task. A task is ready once every direct parent has been visited.
Blocked tasks leave their scripted outcomes unused.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import GATED_EXPERIMENT_ID

_VERIFIED = "verified"
_FAILED = "failed"
_BLOCKED = "blocked"
_MAX_TASKS = 6
_MAX_EDGES = 4
_MAX_ID = 60
_MAX_WORK = 22
_MAX_SERIAL = 19
_MAX_TRACE = 30
_TABLE_ROW_LIMIT = 64
_STATUS_CODES = {_VERIFIED: 1, _FAILED: 2, _BLOCKED: 3}
_SUPPLIED_KEYS = ("task_ids", "edges", "outcomes", "task_count")
_RECORDED_ASSUMPTIONS = (
    "C09-A07, Chapter 9 section 4, is pages 220-221.",
    "Among ready tasks, the earliest declared task is visited next.",
    "A task is dispatched once only when every direct parent is verified.",
    "A true mock outcome verifies the task. A false mock outcome fails it.",
    "A failed or blocked direct parent blocks the child and leaves its outcome unused.",
    "Diagnostic success is separate from whether every task was verified.",
    (
        "Bounds: tasks 6; edges 4; id 60; "
        "work 2*tasks + 3*edges at most 22; "
        "serialized 3*tasks + edges at most 19; "
        "trace 5*tasks + edges at most 30."
    ),
)


class TaskState(BaseModel):
    """One task after the ordered visit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: StrictInt
    status: StrictStr
    blocking_parents: tuple[StrictInt, ...]


class DependencyGatedResult(BaseModel):
    """Visit order, dispatches, and per-task dependency status."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_ids: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]
    outcomes: tuple[bool, ...]
    visit_order: tuple[int, ...]
    dispatch_order: tuple[int, ...]
    states: tuple[TaskState, ...]
    task_count: StrictInt
    dispatch_count: StrictInt
    verified_count: StrictInt
    failed_count: StrictInt
    blocked_count: StrictInt
    all_verified: StrictBool
    mock_invocations: StrictInt
    outputs: tuple[OutputValue, ...]


def execute_mock(outcome: bool) -> bool:
    """Return the scripted verification bit for one admitted dispatch."""
    return outcome


def resolve_dependency_gated_tasks(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the whole graph before any mock dispatch."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    task_ids = _task_ids(supplied)
    _declared_count(supplied, len(task_ids))
    edges = _edges(supplied, task_ids)
    outcomes = _outcomes(supplied, len(task_ids))
    if _visit_order(task_ids, _parents(task_ids, edges)) is None:
        raise ContractViolation("INVALID_PARAMETER", "graph contains a cycle")
    _resource_bounds(len(task_ids), len(edges))
    return _checked(
        experiment,
        {
            "task_ids": task_ids,
            "edges": edges,
            "outcomes": outcomes,
            "task_count": len(task_ids),
        },
    )


def estimate_dependency_gated_tasks(
    raw: Mapping[str, Any] | None = None,
) -> DependencyGatedResult:
    """Validate one graph, then dispatch the mock along the visit order."""
    experiment = _descriptor()
    resolved = resolve_dependency_gated_tasks(experiment, {} if raw is None else raw)
    task_ids = tuple(resolved["task_ids"])
    edges = tuple(tuple(edge) for edge in resolved["edges"])
    outcomes = tuple(resolved["outcomes"])
    simulated = _simulate(task_ids, edges, outcomes)
    return DependencyGatedResult(
        task_ids=task_ids,
        edges=edges,
        outcomes=outcomes,
        visit_order=simulated[0],
        dispatch_order=simulated[1],
        states=simulated[2],
        task_count=len(task_ids),
        dispatch_count=len(simulated[1]),
        verified_count=simulated[3],
        failed_count=simulated[4],
        blocked_count=simulated[5],
        all_verified=simulated[6],
        mock_invocations=simulated[7],
        outputs=_outputs(*simulated, len(task_ids)),
    )


def _simulate(
    task_ids: Sequence[int],
    edges: Sequence[tuple[int, int]],
    outcomes: Sequence[bool],
) -> tuple[Any, ...]:
    parents = _parents(task_ids, edges)
    visit_order = _visit_order(task_ids, parents)
    if visit_order is None:
        raise ContractViolation("INVALID_PARAMETER", "graph contains a cycle")
    scripted = dict(zip(task_ids, outcomes, strict=True))
    status: dict[int, str] = {}
    dispatch: list[int] = []
    invocations = 0
    for task_id in visit_order:
        blocking = [
            parent
            for parent in task_ids
            if parent in parents[task_id] and status[parent] != _VERIFIED
        ]
        if blocking:
            status[task_id] = _BLOCKED
            continue
        observed = execute_mock(scripted[task_id])
        invocations += 1
        dispatch.append(task_id)
        status[task_id] = _VERIFIED if observed is True else _FAILED
    states = tuple(
        TaskState(
            task_id=task_id,
            status=status[task_id],
            blocking_parents=tuple(
                parent
                for parent in task_ids
                if parent in parents[task_id] and status[parent] != _VERIFIED
            ),
        )
        for task_id in task_ids
    )
    verified = sum(item.status == _VERIFIED for item in states)
    failed = sum(item.status == _FAILED for item in states)
    blocked = sum(item.status == _BLOCKED for item in states)
    return (
        visit_order,
        tuple(dispatch),
        states,
        verified,
        failed,
        blocked,
        verified == len(task_ids),
        invocations,
    )


def _visit_order(
    task_ids: Sequence[int],
    parents: Mapping[int, set[int]],
) -> tuple[int, ...] | None:
    pending = set(task_ids)
    order: list[int] = []
    while pending:
        ready = [
            task_id
            for task_id in task_ids
            if task_id in pending and parents[task_id].isdisjoint(pending)
        ]
        if not ready:
            return None
        pending.remove(ready[0])
        order.append(ready[0])
    return tuple(order)


def _parents(
    task_ids: Sequence[int],
    edges: Sequence[tuple[int, int]],
) -> dict[int, set[int]]:
    parents = {task_id: set() for task_id in task_ids}
    for parent, child in edges:
        parents[child].add(parent)
    return parents


def _resource_bounds(task_count: int, edge_count: int) -> None:
    if 2 * task_count + 3 * edge_count > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "graph work exceeds the declared bound")
    if 3 * task_count + edge_count > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized task output exceeds the declared bound",
        )
    if 5 * task_count + edge_count > _MAX_TRACE:
        raise ContractViolation("INVALID_PARAMETER", "trace size exceeds the declared bound")


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == GATED_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged dependency-gated descriptor is missing")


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


def _task_ids(supplied: Mapping[str, Any]) -> tuple[int, ...]:
    if "task_ids" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "task_ids is required")
    value = supplied["task_ids"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "task_ids rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "task_ids requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "task ids must be a nonempty sequence")
    if len(value) > _MAX_TASKS:
        raise ContractViolation("INVALID_PARAMETER", "task count exceeds the declared bound")
    parsed: list[int] = []
    seen: set[int] = set()
    for item in value:
        task_id = _identifier(item, "task id")
        if task_id in seen:
            raise ContractViolation("INVALID_PARAMETER", "task ids must be unique")
        seen.add(task_id)
        parsed.append(task_id)
    return tuple(parsed)


def _declared_count(supplied: Mapping[str, Any], task_count: int) -> None:
    if "task_count" not in supplied:
        return
    value = supplied["task_count"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "task_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "task_count requires an int")
    if value != task_count:
        raise ContractViolation("INVALID_PARAMETER", "task_count does not match the declared tasks")


def _edges(
    supplied: Mapping[str, Any],
    task_ids: Sequence[int],
) -> tuple[tuple[int, int], ...]:
    if "edges" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "edges is required")
    value = supplied["edges"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "edges rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "edges requires a matrix")
    if len(value) > _MAX_EDGES:
        raise ContractViolation("INVALID_PARAMETER", "edge count exceeds the declared bound")
    known = set(task_ids)
    parsed: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for record in value:
        edge = _edge(record, known)
        if edge in seen:
            raise ContractViolation("INVALID_PARAMETER", "edges must be unique")
        seen.add(edge)
        parsed.append(edge)
    return tuple(parsed)


def _edge(record: Any, known: set[int]) -> tuple[int, int]:
    if record is None:
        raise ContractViolation("INVALID_PARAMETER", "edges rejects explicit null")
    if isinstance(record, (str, bytes)) or not isinstance(record, (list, tuple)) or len(record) != 2:
        raise ContractViolation("INVALID_PARAMETER", "edges must contain parent and child")
    parent = _identifier(record[0], "edge endpoint")
    child = _identifier(record[1], "edge endpoint")
    if parent == child:
        raise ContractViolation("INVALID_PARAMETER", "edges reject a self-edge")
    if parent not in known or child not in known:
        raise ContractViolation("INVALID_PARAMETER", "edge endpoint is unknown")
    return (parent, child)


def _outcomes(supplied: Mapping[str, Any], task_count: int) -> tuple[bool, ...]:
    if "outcomes" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "outcomes is required")
    value = supplied["outcomes"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "outcomes rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "outcomes requires a list")
    if len(value) != task_count:
        raise ContractViolation("INVALID_PARAMETER", "outcomes are not aligned with tasks")
    parsed: list[bool] = []
    for item in value:
        if type(item) is not bool:
            raise ContractViolation("INVALID_PARAMETER", "outcomes must be bools")
        parsed.append(item)
    return tuple(parsed)


def _identifier(value: Any, label: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{label} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{label} requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", f"{label} rejects a negative value")
    if value > _MAX_ID:
        raise ContractViolation("INVALID_PARAMETER", f"{label} exceeds the declared bound")
    return value


def _outputs(
    visit_order: Sequence[int],
    dispatch_order: Sequence[int],
    states: Sequence[TaskState],
    verified_count: int,
    failed_count: int,
    blocked_count: int,
    all_verified: bool,
    mock_invocations: int,
    task_count: int,
) -> tuple[OutputValue, ...]:
    blocking = tuple(
        (state.task_id, parent)
        for state in states
        for parent in state.blocking_parents
    )
    return (
        _id_table("visit_order", visit_order),
        _id_table("dispatch_order", dispatch_order),
        _status_table(states),
        _pair_table("blocking_parents", blocking),
        _count("task_count", task_count),
        _count("dispatch_count", len(dispatch_order)),
        _count("verified_count", verified_count),
        _count("failed_count", failed_count),
        _count("blocked_count", blocked_count),
        _count("all_verified", 1 if all_verified else 0),
        _count("mock_invocations", mock_invocations),
    )


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _id_table(output_id: str, task_ids: Sequence[int]) -> OutputValue:
    rows = tuple(
        (ScalarValue(state="finite", value=task_id, unit="count"),) for task_id in task_ids
    )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=("task_id",),
            columns=(ColumnSpec(column_id="task_id", value_type="int", unit="count"),),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )


def _status_table(states: Sequence[TaskState]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=item.task_id, unit="count"),
            ScalarValue(state="finite", value=_STATUS_CODES[item.status], unit="count"),
        )
        for item in states
    )
    columns = (
        ColumnSpec(column_id="task_id", value_type="int", unit="count"),
        ColumnSpec(column_id="status", value_type="int", unit="count"),
    )
    return OutputValue(
        output_id="statuses",
        table=TablePayload(
            column_ids=("task_id", "status"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )


def _pair_table(output_id: str, pairs: Sequence[tuple[int, int]]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=task_id, unit="count"),
            ScalarValue(state="finite", value=parent_id, unit="count"),
        )
        for task_id, parent_id in pairs
    )
    columns = (
        ColumnSpec(column_id="task_id", value_type="int", unit="count"),
        ColumnSpec(column_id="parent_id", value_type="int", unit="count"),
    )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=("task_id", "parent_id"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )
