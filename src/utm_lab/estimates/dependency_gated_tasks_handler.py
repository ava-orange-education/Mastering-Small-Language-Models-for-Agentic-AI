"""Thin Mode A handler for dependency-gated task simulation."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import GATED_EXPERIMENT_ID
from utm_lab.estimates.dependency_gated_tasks import (
    _BLOCKED,
    _FAILED,
    _STATUS_CODES,
    _VERIFIED,
    DependencyGatedResult,
    estimate_dependency_gated_tasks,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "visit_order",
    "dispatch_order",
    "statuses",
    "blocking_parents",
    "task_count",
    "dispatch_count",
    "verified_count",
    "failed_count",
    "blocked_count",
    "all_verified",
    "mock_invocations",
)
_SUMMARY = (
    "topological ordering, declaration-order tie-breaking, dependency gating, "
    "actual dispatch counts, blocking-parent evidence, status conservation, "
    "and simulated workflow outcome hold"
)


class DependencyGatedTaskHandler:
    """Visit one validated graph and check the mock dispatch evidence."""

    def __init__(self) -> None:
        self.calls = 0
        self.mock_calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_dependency_gated_tasks(context.resolved_request.parameters)
        self.mock_calls += estimate.mock_invocations
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: DependencyGatedResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != GATED_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the task outputs failed validation",
                    reason=None if complete else "the task outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: DependencyGatedResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.task_count != len(estimate.task_ids) or len(estimate.states) != estimate.task_count:
        return False
    if tuple(state.task_id for state in estimate.states) != estimate.task_ids:
        return False
    if len(set(estimate.task_ids)) != len(estimate.task_ids):
        return False
    if not _order_holds(estimate) or not _status_holds(estimate):
        return False
    return _counts_hold(estimate) and _outputs_match(estimate)


def _order_holds(estimate: DependencyGatedResult) -> bool:
    parents = {task_id: set() for task_id in estimate.task_ids}
    for parent, child in estimate.edges:
        parents[child].add(parent)
    pending = set(estimate.task_ids)
    order: list[int] = []
    while pending:
        ready = [
            task_id
            for task_id in estimate.task_ids
            if task_id in pending and parents[task_id].isdisjoint(pending)
        ]
        if not ready:
            return False
        pending.remove(ready[0])
        order.append(ready[0])
    return tuple(order) == estimate.visit_order


def _status_holds(estimate: DependencyGatedResult) -> bool:
    parents = {task_id: set() for task_id in estimate.task_ids}
    for parent, child in estimate.edges:
        parents[child].add(parent)
    status = {state.task_id: state.status for state in estimate.states}
    scripted = dict(zip(estimate.task_ids, estimate.outcomes, strict=True))
    dispatched: list[int] = []
    for task_id in estimate.visit_order:
        blocking = [
            parent
            for parent in estimate.task_ids
            if parent in parents[task_id] and status[parent] != _VERIFIED
        ]
        state = next(item for item in estimate.states if item.task_id == task_id)
        if state.blocking_parents != tuple(blocking):
            return False
        if blocking:
            if state.status != _BLOCKED or task_id in estimate.dispatch_order:
                return False
            continue
        if state.status == _VERIFIED and scripted[task_id] is not True:
            return False
        if state.status == _FAILED and scripted[task_id] is not False:
            return False
        if state.status not in {_VERIFIED, _FAILED}:
            return False
        dispatched.append(task_id)
    return tuple(dispatched) == estimate.dispatch_order and len(set(dispatched)) == len(dispatched)


def _counts_hold(estimate: DependencyGatedResult) -> bool:
    verified = sum(state.status == _VERIFIED for state in estimate.states)
    failed = sum(state.status == _FAILED for state in estimate.states)
    blocked = sum(state.status == _BLOCKED for state in estimate.states)
    if (verified, failed, blocked) != (
        estimate.verified_count,
        estimate.failed_count,
        estimate.blocked_count,
    ):
        return False
    if verified + failed + blocked != estimate.task_count:
        return False
    if estimate.dispatch_count != len(estimate.dispatch_order):
        return False
    if estimate.dispatch_count != verified + failed or estimate.mock_invocations != estimate.dispatch_count:
        return False
    return estimate.all_verified is (verified == estimate.task_count and blocked == 0 and failed == 0)


def _outputs_match(estimate: DependencyGatedResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    if not _ids(outputs["visit_order"].table, estimate.visit_order):
        return False
    if not _ids(outputs["dispatch_order"].table, estimate.dispatch_order):
        return False
    statuses = outputs["statuses"].table
    if statuses is None or len(statuses.rows) != len(estimate.states):
        return False
    for row, state in zip(statuses.rows, estimate.states, strict=True):
        if row[0].value != state.task_id or row[1].value != _STATUS_CODES[state.status]:
            return False
    blocking = outputs["blocking_parents"].table
    expected = [
        (state.task_id, parent)
        for state in estimate.states
        for parent in state.blocking_parents
    ]
    if blocking is None or len(blocking.rows) != len(expected):
        return False
    observed = [(row[0].value, row[1].value) for row in blocking.rows]
    if observed != expected:
        return False
    return (
        _scalar(outputs["task_count"].scalar, estimate.task_count)
        and _scalar(outputs["dispatch_count"].scalar, estimate.dispatch_count)
        and _scalar(outputs["verified_count"].scalar, estimate.verified_count)
        and _scalar(outputs["failed_count"].scalar, estimate.failed_count)
        and _scalar(outputs["blocked_count"].scalar, estimate.blocked_count)
        and _scalar(outputs["all_verified"].scalar, 1 if estimate.all_verified else 0)
        and _scalar(outputs["mock_invocations"].scalar, estimate.mock_invocations)
    )


def _ids(table: object, task_ids: tuple[int, ...]) -> bool:
    if table is None or len(table.rows) != len(task_ids):  # type: ignore[attr-defined]
        return False
    return [row[0].value for row in table.rows] == list(task_ids)  # type: ignore[attr-defined]


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
