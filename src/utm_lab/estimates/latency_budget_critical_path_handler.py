"""Thin Mode A handler for a synthetic serial and critical-path budget."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import LATENCY_BUDGET_EXPERIMENT_ID
from utm_lab.estimates.latency_budget_critical_path import (
    LatencyBudget,
    estimate_latency_budget,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "finishes",
    "critical_path",
    "stage_sum",
    "critical_path_duration",
    "queue_ms",
    "retry_ms",
    "serial_total",
    "dag_total",
)
_SUMMARY = (
    "declaration-order finish times, recurrence consistency, valid critical-path "
    "reconstruction, deterministic ties, exact stage sums, and external-delay "
    "accounting hold"
)


class LatencyBudgetHandler:
    """Budget one synthetic graph and check the critical-path contract."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_latency_budget(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: LatencyBudget) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != LATENCY_BUDGET_EXPERIMENT_ID:
            continue
        for declared in experiment.relevant_checks:
            if declared.scope != "per_run" or not declared.mandatory:
                continue
            evidence.append(
                CheckEvidence(
                    check_id=declared.check_id,
                    revision=declared.revision,
                    scope=declared.scope,
                    status="pass" if complete else "fail",
                    mandatory=True,
                    expected_summary=_SUMMARY,
                    actual_summary=_SUMMARY if complete else "the latency budget failed validation",
                    reason=None if complete else "the latency budget failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: LatencyBudget) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.stage_sum != sum(estimate.durations):
        return False
    external = estimate.queue_ms + estimate.retry_ms
    if estimate.serial_total != estimate.stage_sum + external:
        return False
    if estimate.dag_total != estimate.critical_path_duration + external:
        return False
    if not _recurrence_holds(estimate):
        return False
    return _outputs_match(estimate)


def _recurrence_holds(estimate: LatencyBudget) -> bool:
    index = {stage_id: position for position, stage_id in enumerate(estimate.stage_ids)}
    predecessors: list[list[str]] = [[] for _ in estimate.stage_ids]
    successors: list[list[str]] = [[] for _ in estimate.stage_ids]
    for predecessor, successor in estimate.edges:
        predecessors[index[successor]].append(predecessor)
        successors[index[predecessor]].append(successor)
    for position, stage_id in enumerate(estimate.stage_ids):
        best = 0
        best_index: int | None = None
        for predecessor in predecessors[position]:
            pred_index = index[predecessor]
            finish = estimate.finish_times[pred_index]
            earlier = best_index is None or pred_index < best_index
            if best_index is None or finish > best or (finish == best and earlier):
                best = finish
                best_index = pred_index
        if estimate.finish_times[position] != estimate.durations[position] + best:
            return False
        expected = None if best_index is None else estimate.stage_ids[best_index]
        if estimate.predecessors[position] != expected:
            return False
    terminals = [position for position, outgoing in enumerate(successors) if not outgoing]
    selected = min(terminals, key=lambda position: (-estimate.finish_times[position], position))
    if estimate.critical_path_duration != estimate.finish_times[selected]:
        return False
    walked: list[str] = []
    cursor: int | None = selected
    seen: set[int] = set()
    while cursor is not None:
        if cursor in seen:
            return False
        seen.add(cursor)
        walked.append(estimate.stage_ids[cursor])
        predecessor = estimate.predecessors[cursor]
        cursor = None if predecessor is None else index[predecessor]
    walked.reverse()
    if tuple(walked) != estimate.critical_path:
        return False
    edge_set = set(estimate.edges)
    linked = all((walked[item], walked[item + 1]) in edge_set for item in range(len(walked) - 1))
    if not linked:
        return False
    path_sum = sum(estimate.durations[index[stage_id]] for stage_id in walked)
    return path_sum == estimate.critical_path_duration


def _outputs_match(estimate: LatencyBudget) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    finishes = outputs["finishes"].table
    path = outputs["critical_path"].table
    if finishes is None or path is None:
        return False
    if len(finishes.rows) != len(estimate.stage_ids) or len(path.rows) != len(estimate.critical_path):
        return False
    for position, row in enumerate(finishes.rows):
        if row[0].value != position or row[1].reason_code != estimate.stage_ids[position]:
            return False
        if row[2].value != estimate.finish_times[position]:
            return False
    for position, row in enumerate(path.rows):
        if row[0].value != position or row[1].reason_code != estimate.critical_path[position]:
            return False
    scalars = (
        ("stage_sum", estimate.stage_sum),
        ("critical_path_duration", estimate.critical_path_duration),
        ("queue_ms", estimate.queue_ms),
        ("retry_ms", estimate.retry_ms),
        ("serial_total", estimate.serial_total),
        ("dag_total", estimate.dag_total),
    )
    return all(_ms(outputs[output_id].scalar, value) for output_id, value in scalars)


def _ms(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value and cell.unit == "ms"
