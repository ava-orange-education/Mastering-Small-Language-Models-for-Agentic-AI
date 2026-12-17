"""Thin Mode A handler for the working-context budget planner."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import PLANNER_EXPERIMENT_ID
from utm_lab.estimates.working_context_budget_planner import (
    _STATUS_CODES,
    WorkingContextPlan,
    estimate_working_context,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = ("status", "item_budget", "required_cost", "deficit")
_SELECTION_OUTPUTS = ("selected", "omitted_optional", "used", "remaining")
_SUMMARY = (
    "required-item inclusion, optional selection rules, ordering, uniqueness, "
    "exact budget accounting, and the infeasible-result representation hold"
)


class WorkingContextBudgetHandler:
    """Build one fresh greedy plan and check it against the selection rules."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_working_context(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: WorkingContextPlan) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != PLANNER_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the planner outputs failed validation",
                    reason=None if complete else "the planner outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: WorkingContextPlan) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.status not in _STATUS_CODES:
        return False
    if not _budget_holds(estimate) or not _selection_holds(estimate):
        return False
    return _outputs_match(estimate, present)


def _budget_holds(estimate: WorkingContextPlan) -> bool:
    expected = estimate.capacity - estimate.generation_reserve - estimate.overhead
    if estimate.item_budget != expected or estimate.item_budget < 0:
        return False
    costs = {record[0]: record[1] for record in estimate.items}
    if len(costs) != len(estimate.items):
        return False
    if any(item_id not in costs for item_id in estimate.required):
        return False
    if len(estimate.required) != len(set(estimate.required)):
        return False
    required_cost = sum(costs[item_id] for item_id in estimate.required)
    return estimate.required_cost == required_cost


def _selection_holds(estimate: WorkingContextPlan) -> bool:
    costs = {record[0]: record[1] for record in estimate.items}
    over = estimate.required_cost > estimate.item_budget
    if over:
        return (
            estimate.status == "required_over_budget"
            and estimate.deficit == estimate.required_cost - estimate.item_budget
            and estimate.selected is None
            and estimate.omitted_optional is None
            and estimate.used is None
            and estimate.remaining is None
        )
    chosen, remaining = _greedy(estimate, costs)
    selected = tuple(record[0] for record in estimate.items if record[0] in chosen)
    omitted = tuple(
        record[0]
        for record in estimate.items
        if record[0] not in chosen and record[0] not in set(estimate.required)
    )
    if estimate.status != "feasible" or estimate.deficit != 0:
        return False
    if estimate.selected != selected or estimate.omitted_optional != omitted:
        return False
    if estimate.used is None or estimate.remaining is None:
        return False
    used = sum(costs[item_id] for item_id in selected)
    if estimate.used != used or estimate.remaining != remaining:
        return False
    if estimate.used + estimate.remaining != estimate.item_budget:
        return False
    reserved = estimate.generation_reserve + estimate.overhead + estimate.used
    if reserved > estimate.capacity:
        return False
    return _ordered_and_unique(estimate, selected, omitted)


def _greedy(
    estimate: WorkingContextPlan,
    costs: dict[int, int],
) -> tuple[set[int], int]:
    required = set(estimate.required)
    remaining = estimate.item_budget - estimate.required_cost
    optionals = [
        (index, record)
        for index, record in enumerate(estimate.items)
        if record[0] not in required
    ]
    chosen = set(required)
    for _index, record in sorted(optionals, key=lambda pair: (-pair[1][2], pair[0])):
        if costs[record[0]] <= remaining:
            chosen.add(record[0])
            remaining -= costs[record[0]]
    return chosen, remaining


def _ordered_and_unique(
    estimate: WorkingContextPlan,
    selected: tuple[int, ...],
    omitted: tuple[int, ...],
) -> bool:
    if len(selected) != len(set(selected)) or len(omitted) != len(set(omitted)):
        return False
    if set(estimate.required) - set(selected):
        return False
    input_ids = [record[0] for record in estimate.items]
    if list(selected) != [item_id for item_id in input_ids if item_id in set(selected)]:
        return False
    optional_ids = [item_id for item_id in input_ids if item_id not in set(estimate.required)]
    return list(omitted) == [item_id for item_id in optional_ids if item_id in set(omitted)]


def _outputs_match(estimate: WorkingContextPlan, present: set[str]) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    if not _scalar(outputs["status"].scalar, _STATUS_CODES[estimate.status]):
        return False
    if not _scalar(outputs["item_budget"].scalar, estimate.item_budget):
        return False
    if not _scalar(outputs["required_cost"].scalar, estimate.required_cost):
        return False
    if not _scalar(outputs["deficit"].scalar, estimate.deficit):
        return False
    if estimate.status == "required_over_budget":
        return all(output_id not in present for output_id in _SELECTION_OUTPUTS)
    if any(output_id not in present for output_id in _SELECTION_OUTPUTS):
        return False
    if estimate.selected is None or estimate.omitted_optional is None:
        return False
    if estimate.used is None or estimate.remaining is None:
        return False
    return (
        _ids(outputs["selected"].table, estimate.selected)
        and _ids(outputs["omitted_optional"].table, estimate.omitted_optional)
        and _scalar(outputs["used"].scalar, estimate.used)
        and _scalar(outputs["remaining"].scalar, estimate.remaining)
    )


def _ids(table: object, item_ids: tuple[int, ...]) -> bool:
    if table is None or len(table.rows) != len(item_ids):  # type: ignore[attr-defined]
        return False
    return [row[0].value for row in table.rows] == list(item_ids)  # type: ignore[attr-defined]


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
