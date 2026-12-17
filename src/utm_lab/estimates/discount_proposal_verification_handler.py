"""Thin Mode A handler for discount proposal verification."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import DISCOUNT_EXPERIMENT_ID
from utm_lab.estimates.discount_proposal_verification import (
    DiscountProposalResult,
    estimate_discount_proposal,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = ("expected_final_cents", "signed_difference", "matches")
_SUMMARY = (
    "exact final-price arithmetic, half-up rounding, signed difference, "
    "and verification consistency hold"
)


class DiscountProposalHandler:
    """Calculate one final price and check the proposal against it."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_discount_proposal(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: DiscountProposalResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != DISCOUNT_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the discount outputs failed validation",
                    reason=None if complete else "the discount outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: DiscountProposalResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    numerator = estimate.base_cents * (10_000 - estimate.discount_bps)
    expected = (numerator + 5_000) // 10_000
    difference = estimate.proposed_final_cents - expected
    if estimate.numerator != numerator or estimate.expected_final_cents != expected:
        return False
    if estimate.signed_difference != difference:
        return False
    if estimate.matches is not (difference == 0):
        return False
    outputs = {item.output_id: item for item in estimate.outputs}
    return (
        _scalar(outputs["expected_final_cents"].scalar, expected)
        and _scalar(outputs["signed_difference"].scalar, difference)
        and _scalar(outputs["matches"].scalar, 1 if difference == 0 else 0)
    )


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
