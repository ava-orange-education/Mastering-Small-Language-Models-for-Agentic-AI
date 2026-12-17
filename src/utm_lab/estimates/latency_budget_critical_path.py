"""Serial stage sum and DAG critical-path budget from synthetic durations.

C12-M01, Chapter 12 section 1, p. 281, is the public reference. The DAG
recurrence and the deterministic tie policy are supplementary. Durations and
delays are caller-supplied synthetic estimates in milliseconds.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import LATENCY_BUDGET_EXPERIMENT_ID

_MAX_STAGES = 4
_MAX_EDGES = 6
_MAX_ID = 8
_MAX_DURATION = 100
_MAX_AGGREGATE = 160
_MAX_DELAY = 32
_MAX_WORK = 24
_MAX_SERIAL = 64
_SCALAR_COUNT = 6
_TABLE_ROW_LIMIT = 16
_SUPPLIED_KEYS = ("stage_ids", "durations", "edges", "queue_ms", "retry_ms")


class LatencyBudget(BaseModel):
    """Declaration-order finishes and one reconstructed critical path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_ids: tuple[str, ...]
    durations: tuple[int, ...]
    edges: tuple[tuple[str, str], ...]
    queue_ms: StrictInt
    retry_ms: StrictInt
    finish_times: tuple[int, ...]
    predecessors: tuple[StrictStr | None, ...]
    critical_path: tuple[str, ...]
    stage_sum: StrictInt
    critical_path_duration: StrictInt
    serial_total: StrictInt
    dag_total: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_latency_budget(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the whole graph before a lease or a handler runs."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    stage_ids, durations = _stages(supplied)
    edges = _edges(supplied, stage_ids)
    queue_ms = _delay(supplied, "queue_ms")
    retry_ms = _delay(supplied, "retry_ms")
    _acyclic(stage_ids, edges)
    stage_sum = sum(durations)
    work = len(stage_ids) + len(edges) + stage_sum // 10
    if work > _MAX_WORK:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "arithmetic work exceeds the declared bound",
        )
    budget = evaluate_latency(stage_ids, durations, edges, queue_ms, retry_ms)
    if serialized_size(stage_ids, budget.critical_path) > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized output exceeds the declared bound",
        )
    return _checked(
        experiment,
        {
            "stage_ids": stage_ids,
            "durations": durations,
            "edges": edges,
            "queue_ms": queue_ms,
            "retry_ms": retry_ms,
        },
    )


def estimate_latency_budget(raw: Mapping[str, Any] | None = None) -> LatencyBudget:
    """Resolve one graph, then return its serial and critical-path totals."""
    experiment = _descriptor()
    resolved = resolve_latency_budget(experiment, {} if raw is None else raw)
    budget = evaluate_latency(
        resolved["stage_ids"],
        resolved["durations"],
        resolved["edges"],
        resolved["queue_ms"],
        resolved["retry_ms"],
    )
    return _assemble(budget)


def evaluate_latency(
    stage_ids: Sequence[str],
    durations: Sequence[int],
    edges: Sequence[Sequence[str]],
    queue_ms: int,
    retry_ms: int,
) -> LatencyBudget:
    """Finish each stage from its earliest predecessor and add delays once."""
    ids = tuple(stage_ids)
    costs = tuple(durations)
    links = tuple((edge[0], edge[1]) for edge in edges)
    index = {stage_id: position for position, stage_id in enumerate(ids)}
    predecessors = _predecessors(ids, links, index)
    successors = _successors(ids, links, index)
    order = _topological_order(ids, successors)
    finishes = [0] * len(ids)
    chosen: list[str | None] = [None] * len(ids)
    for node in order:
        best = 0
        best_index: int | None = None
        for pred in predecessors[node]:
            pred_index = index[pred]
            finish = finishes[pred_index]
            earlier = best_index is None or pred_index < best_index
            if best_index is None or finish > best or (finish == best and earlier):
                best = finish
                best_index = pred_index
        finishes[node] = costs[node] + best
        chosen[node] = None if best_index is None else ids[best_index]
    terminals = [node for node in range(len(ids)) if not successors[node]]
    selected = min(terminals, key=lambda node: (-finishes[node], node))
    path = _path(ids, chosen, index, selected)
    stage_sum = sum(costs)
    critical = finishes[selected]
    return LatencyBudget(
        stage_ids=ids,
        durations=costs,
        edges=links,
        queue_ms=queue_ms,
        retry_ms=retry_ms,
        finish_times=tuple(finishes),
        predecessors=tuple(chosen),
        critical_path=path,
        stage_sum=stage_sum,
        critical_path_duration=critical,
        serial_total=stage_sum + queue_ms + retry_ms,
        dag_total=critical + queue_ms + retry_ms,
        outputs=(),
    )


def serialized_size(stage_ids: Sequence[str], critical_path: Sequence[str]) -> int:
    """Count scalar fields, row counts, and both ID length sums."""
    return (
        _SCALAR_COUNT
        + len(stage_ids)
        + len(critical_path)
        + sum(len(stage_id) for stage_id in stage_ids)
        + sum(len(stage_id) for stage_id in critical_path)
    )


def _assemble(budget: LatencyBudget) -> LatencyBudget:
    path_sum = sum(
        budget.durations[budget.stage_ids.index(stage_id)] for stage_id in budget.critical_path
    )
    if path_sum != budget.critical_path_duration:
        raise ContractViolation("OUTPUT_CONTRACT", "critical path duration drifted")
    return budget.model_copy(update={"outputs": _outputs(budget)})


def _stages(supplied: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[int, ...]]:
    stage_ids = _stage_ids(supplied)
    durations = _durations(supplied)
    if len(stage_ids) != len(durations):
        raise ContractViolation("INVALID_PARAMETER", "stage records are malformed")
    if sum(durations) > _MAX_AGGREGATE:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "aggregate duration exceeds the declared bound",
        )
    return stage_ids, durations


def _stage_ids(supplied: Mapping[str, Any]) -> tuple[str, ...]:
    if "stage_ids" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "stage_ids is required")
    value = supplied["stage_ids"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "stage_ids rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "stage_ids requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "stage collection is empty")
    if len(value) > _MAX_STAGES:
        raise ContractViolation("INVALID_PARAMETER", "stage count exceeds the declared bound")
    stage_ids: list[str] = []
    seen: set[str] = set()
    for item in value:
        if type(item) is not str:
            raise ContractViolation("INVALID_PARAMETER", "stage_ids requires strings")
        if item == "":
            raise ContractViolation("INVALID_PARAMETER", "stage id is empty")
        if len(item) > _MAX_ID:
            raise ContractViolation("INVALID_PARAMETER", "stage id exceeds the declared bound")
        if item in seen:
            raise ContractViolation("INVALID_PARAMETER", "stage ids must be unique")
        seen.add(item)
        stage_ids.append(item)
    return tuple(stage_ids)


def _durations(supplied: Mapping[str, Any]) -> tuple[int, ...]:
    if "durations" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "durations is required")
    value = supplied["durations"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "durations rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "durations requires a list")
    durations: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "duration requires an int")
        if item < 0 or item > _MAX_DURATION:
            raise ContractViolation("INVALID_PARAMETER", "duration is outside the declared range")
        durations.append(item)
    return tuple(durations)


def _edges(supplied: Mapping[str, Any], stage_ids: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    if "edges" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "edges is required")
    value = supplied["edges"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "edges rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "edges are malformed")
    if len(value) > _MAX_EDGES:
        raise ContractViolation("INVALID_PARAMETER", "edge count exceeds the declared bound")
    known = set(stage_ids)
    edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in value:
        if isinstance(item, (str, bytes)) or not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ContractViolation("INVALID_PARAMETER", "edges are malformed")
        predecessor, successor = item
        if type(predecessor) is not str or type(successor) is not str:
            raise ContractViolation("INVALID_PARAMETER", "edges are malformed")
        if predecessor == successor:
            raise ContractViolation("INVALID_PARAMETER", "edge is a self-edge")
        if predecessor not in known or successor not in known:
            raise ContractViolation("INVALID_PARAMETER", "edge endpoint is unknown")
        edge = (predecessor, successor)
        if edge in seen:
            raise ContractViolation("INVALID_PARAMETER", "edges are duplicated")
        seen.add(edge)
        edges.append(edge)
    return tuple(edges)


def _delay(supplied: Mapping[str, Any], key: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0 or value > _MAX_DELAY:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the declared range")
    return value


def _acyclic(stage_ids: tuple[str, ...], edges: tuple[tuple[str, str], ...]) -> None:
    index = {stage_id: position for position, stage_id in enumerate(stage_ids)}
    indegree = [0] * len(stage_ids)
    successors: list[list[int]] = [[] for _ in stage_ids]
    for predecessor, successor in edges:
        indegree[index[successor]] += 1
        successors[index[predecessor]].append(index[successor])
    ready = {node for node, degree in enumerate(indegree) if degree == 0}
    seen = 0
    while ready:
        node = min(ready)
        ready.remove(node)
        seen += 1
        for successor in successors[node]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.add(successor)
    if seen != len(stage_ids):
        raise ContractViolation("INVALID_PARAMETER", "graph contains a cycle")


def _predecessors(
    stage_ids: tuple[str, ...],
    edges: tuple[tuple[str, str], ...],
    index: dict[str, int],
) -> tuple[tuple[str, ...], ...]:
    grouped: list[list[str]] = [[] for _ in stage_ids]
    for predecessor, successor in edges:
        grouped[index[successor]].append(predecessor)
    return tuple(tuple(items) for items in grouped)


def _successors(
    stage_ids: tuple[str, ...],
    edges: tuple[tuple[str, str], ...],
    index: dict[str, int],
) -> tuple[tuple[str, ...], ...]:
    grouped: list[list[str]] = [[] for _ in stage_ids]
    for predecessor, successor in edges:
        grouped[index[predecessor]].append(successor)
    return tuple(tuple(items) for items in grouped)


def _topological_order(
    stage_ids: tuple[str, ...],
    successors: tuple[tuple[str, ...], ...],
) -> tuple[int, ...]:
    index = {stage_id: position for position, stage_id in enumerate(stage_ids)}
    indegree = [0] * len(stage_ids)
    for outgoing in successors:
        for successor in outgoing:
            indegree[index[successor]] += 1
    ready = {node for node, degree in enumerate(indegree) if degree == 0}
    order: list[int] = []
    while ready:
        node = min(ready)
        ready.remove(node)
        order.append(node)
        for successor in successors[node]:
            successor_index = index[successor]
            indegree[successor_index] -= 1
            if indegree[successor_index] == 0:
                ready.add(successor_index)
    if len(order) != len(stage_ids):
        raise ContractViolation("INVALID_PARAMETER", "graph contains a cycle")
    return tuple(order)


def _path(
    stage_ids: tuple[str, ...],
    chosen: Sequence[str | None],
    index: dict[str, int],
    selected: int,
) -> tuple[str, ...]:
    path: list[str] = []
    cursor: int | None = selected
    while cursor is not None:
        path.append(stage_ids[cursor])
        predecessor = chosen[cursor]
        cursor = None if predecessor is None else index[predecessor]
    path.reverse()
    return tuple(path)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == LATENCY_BUDGET_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged latency budget descriptor is missing")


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


def _outputs(budget: LatencyBudget) -> tuple[OutputValue, ...]:
    finishes = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="unavailable", reason_code=stage_id, unit="id"),
            ScalarValue(state="finite", value=finish, unit="ms"),
        )
        for index, (stage_id, finish) in enumerate(
            zip(budget.stage_ids, budget.finish_times, strict=True)
        )
    )
    path = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="unavailable", reason_code=stage_id, unit="id"),
        )
        for index, stage_id in enumerate(budget.critical_path)
    )
    return (
        _table(
            "finishes",
            ("position", "stage_id", "finish_ms"),
            ("int", "tagged_scalar", "int"),
            finishes,
        ),
        _table(
            "critical_path",
            ("position", "stage_id"),
            ("int", "tagged_scalar"),
            path,
        ),
        _ms("stage_sum", budget.stage_sum),
        _ms("critical_path_duration", budget.critical_path_duration),
        _ms("queue_ms", budget.queue_ms),
        _ms("retry_ms", budget.retry_ms),
        _ms("serial_total", budget.serial_total),
        _ms("dag_total", budget.dag_total),
    )


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    value_types: tuple[str, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=column_ids,
            columns=tuple(
                ColumnSpec(column_id=column_id, value_type=value_type, unit=None)  # type: ignore[arg-type]
                for column_id, value_type in zip(column_ids, value_types, strict=True)
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )


def _ms(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="ms"),
    )
