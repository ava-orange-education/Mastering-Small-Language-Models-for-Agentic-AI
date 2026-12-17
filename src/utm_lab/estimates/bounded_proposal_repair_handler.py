"""Thin Mode A handler for bounded proposal repair."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import REPAIR_EXPERIMENT_ID
from utm_lab.estimates.bounded_proposal_repair import (
    _BUDGET_EXHAUSTED,
    _GOAL,
    _REVISION_LIMIT,
    _SCRIPT_EXHAUSTED,
    _STOP_CODES,
    BoundedProposalRepairResult,
    estimate_bounded_proposal_repair,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "expected_final_cents",
    "trace",
    "validation_count",
    "revisions_used",
    "remaining_budget",
    "goal_verified",
    "stop_reason",
)
_SUMMARY = (
    "ordered trace integrity, exact signed differences, validation and revision counts, "
    "budget conservation, stop-reason precedence, first-success termination, "
    "and accepted-price presence hold"
)


class BoundedProposalRepairHandler:
    """Repair one proposal and check the trace against the discount verifier."""

    def __init__(self) -> None:
        self.calls = 0
        self.verification_calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_bounded_proposal_repair(context.resolved_request.parameters)
        self.verification_calls += estimate.verification_count
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: BoundedProposalRepairResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != REPAIR_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the repair outputs failed validation",
                    reason=None if complete else "the repair outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: BoundedProposalRepairResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.stop_reason not in _STOP_CODES:
        return False
    expected = (estimate.base_cents * (10_000 - estimate.discount_bps) + 5_000) // 10_000
    if estimate.expected_final_cents != expected or not _trace_holds(estimate, expected):
        return False
    if estimate.validation_count != len(estimate.trace):
        return False
    if estimate.verification_count != estimate.validation_count:
        return False
    used = sum(step.consumed for step in estimate.trace)
    if estimate.revisions_used != used:
        return False
    if estimate.remaining_budget != estimate.repair_budget - used:
        return False
    if not _stopped(estimate, used):
        return False
    return _outputs_match(estimate, expected)


def _trace_holds(estimate: BoundedProposalRepairResult, expected: int) -> bool:
    if not estimate.trace:
        return False
    remaining = estimate.repair_budget
    for index, step in enumerate(estimate.trace):
        difference = step.proposed_cents - expected
        if step.attempt != index + 1 or step.signed_difference != difference:
            return False
        if step.verified is not (difference == 0):
            return False
        if index == 0:
            if step.proposed_cents != estimate.initial_proposed_cents or step.consumed != 0:
                return False
        else:
            if step.consumed != 1 or step.proposed_cents != estimate.revisions[index - 1]:
                return False
            remaining -= 1
        if step.remaining_budget != remaining:
            return False
        if step.verified and index != len(estimate.trace) - 1:
            return False
    return True


def _stopped(estimate: BoundedProposalRepairResult, used: int) -> bool:
    last = estimate.trace[-1]
    if last.verified:
        return (
            estimate.goal_verified
            and estimate.stop_reason == _GOAL
            and estimate.accepted_price == last.proposed_cents
        )
    if estimate.goal_verified or estimate.accepted_price is not None:
        return False
    if used >= estimate.max_revisions:
        return estimate.stop_reason == _REVISION_LIMIT
    if estimate.remaining_budget == 0:
        return estimate.stop_reason == _BUDGET_EXHAUSTED
    if used >= len(estimate.revisions):
        return estimate.stop_reason == _SCRIPT_EXHAUSTED
    return False


def _outputs_match(estimate: BoundedProposalRepairResult, expected: int) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    table = outputs["trace"].table
    if table is None or len(table.rows) != len(estimate.trace):
        return False
    for row, step in zip(table.rows, estimate.trace, strict=True):
        values = (
            step.attempt,
            step.proposed_cents,
            step.signed_difference,
            1 if step.verified else 0,
            step.consumed,
            step.remaining_budget,
        )
        if any(cell.state != "finite" or cell.value != value for cell, value in zip(row, values, strict=True)):
            return False
    matched = (
        _scalar(outputs["expected_final_cents"].scalar, expected)
        and _scalar(outputs["validation_count"].scalar, estimate.validation_count)
        and _scalar(outputs["revisions_used"].scalar, estimate.revisions_used)
        and _scalar(outputs["remaining_budget"].scalar, estimate.remaining_budget)
        and _scalar(outputs["goal_verified"].scalar, 1 if estimate.goal_verified else 0)
        and _scalar(outputs["stop_reason"].scalar, _STOP_CODES[estimate.stop_reason])
    )
    if not matched:
        return False
    accepted = outputs.get("accepted_price")
    if estimate.accepted_price is None:
        return accepted is None
    return accepted is not None and _scalar(accepted.scalar, estimate.accepted_price)


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
