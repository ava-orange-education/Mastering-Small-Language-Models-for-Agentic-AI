"""Thin Mode A handler for budgeted prefix context packing."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import PREFIX_EXPERIMENT_ID
from utm_lab.estimates.prefix_context_packing import (
    PrefixPackingResult,
    estimate_prefix_packing,
    pack_prefix,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "selected",
    "omitted",
    "first_overflow",
    "prompt_limit",
    "used_prompt_cost",
    "evidence_cost",
    "unused_prompt_capacity",
    "generation_reserve",
)
_SUMMARY = (
    "exact selected-prefix and omitted-suffix ordering, first-overflow semantics, "
    "cost conservation, generation reserve, and prompt-capacity compliance hold"
)


class PrefixContextPackingHandler:
    """Pack one bounded evidence prefix and check its accounting."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_prefix_packing(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: PrefixPackingResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != PREFIX_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the packing outputs failed validation",
                    reason=None if complete else "the packing outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: PrefixPackingResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    packed = pack_prefix(
        estimate.mandatory_prompt_cost,
        estimate.prompt_limit,
        estimate.evidence_ids,
        estimate.evidence_costs,
    )
    costs = dict(zip(estimate.evidence_ids, estimate.evidence_costs, strict=True))
    evidence_cost = sum(costs[evidence_id] for evidence_id in estimate.selected_ids)
    used = estimate.mandatory_prompt_cost + evidence_cost
    if estimate.prompt_limit != estimate.total_budget - estimate.generation_reserve:
        return False
    if (
        estimate.selected_ids != packed.selected_ids
        or estimate.omitted_ids != packed.omitted_ids
        or estimate.first_overflow_id != packed.first_overflow_id
        or estimate.selected_ids + estimate.omitted_ids != estimate.evidence_ids
    ):
        return False
    if estimate.evidence_cost != evidence_cost or estimate.used_prompt_cost != used:
        return False
    if estimate.unused_prompt_capacity != estimate.prompt_limit - used:
        return False
    if used + estimate.generation_reserve > estimate.total_budget:
        return False
    return _outputs_match(estimate)


def _outputs_match(estimate: PrefixPackingResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    if not _ids_match(outputs["selected"].table, estimate.selected_ids):
        return False
    if not _ids_match(outputs["omitted"].table, estimate.omitted_ids):
        return False
    overflow = outputs["first_overflow"].table
    if overflow is None:
        return False
    if estimate.first_overflow_id is None:
        if overflow.rows != ():
            return False
    elif len(overflow.rows) != 1 or overflow.rows[0][0].reason_code != estimate.first_overflow_id:
        return False
    return (
        _scalar(outputs["prompt_limit"].scalar, estimate.prompt_limit)
        and _scalar(outputs["used_prompt_cost"].scalar, estimate.used_prompt_cost)
        and _scalar(outputs["evidence_cost"].scalar, estimate.evidence_cost)
        and _scalar(outputs["unused_prompt_capacity"].scalar, estimate.unused_prompt_capacity)
        and _scalar(outputs["generation_reserve"].scalar, estimate.generation_reserve)
    )


def _ids_match(table: object, evidence_ids: tuple[str, ...]) -> bool:
    if table is None or len(table.rows) != len(evidence_ids):  # type: ignore[attr-defined]
        return False
    for index, (row, evidence_id) in enumerate(
        zip(table.rows, evidence_ids, strict=True)  # type: ignore[attr-defined]
    ):
        if (row[0].value, row[1].reason_code) != (index, evidence_id):
            return False
    return True


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
