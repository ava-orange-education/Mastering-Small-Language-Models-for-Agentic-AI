"""Thin Mode A handler for a synthetic retraining-review trigger."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import RETRAIN_EXPERIMENT_ID
from utm_lab.estimates.retraining_review_trigger import (
    RetrainingReview,
    estimate_retraining_review,
    evaluate_retraining_review,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = ("numerator", "urgency", "threshold_met", "decision")
_SUMMARY = "exact numerator, normalized urgency, threshold comparison, and review decision hold"
_FAIL = "the retraining review trigger failed validation"


class RetrainingReviewHandler:
    """Score one synthetic review and check the exact basis-point numerator."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_retraining_review(parameters)
        measured = evaluate_retraining_review(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: RetrainingReview,
    measured: RetrainingReview,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != RETRAIN_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else _FAIL,
                    evidence_reference=estimate.decision if complete else None,
                    reason=None if complete else _FAIL,
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: RetrainingReview, measured: RetrainingReview) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate.numerator != measured.numerator or estimate.urgency != measured.urgency:
        return False
    if estimate.threshold_met != measured.threshold_met or estimate.decision != measured.decision:
        return False
    if estimate.decision_code != measured.decision_code:
        return False
    return _outputs_match(estimate)


def _outputs_match(estimate: RetrainingReview) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    urgency = outputs["urgency"].scalar
    return (
        _count(outputs["numerator"].scalar, estimate.numerator)
        and urgency is not None
        and urgency.state == "finite"
        and urgency.value == estimate.urgency
        and _count(outputs["threshold_met"].scalar, estimate.threshold_met)
        and _count(outputs["decision"].scalar, estimate.decision_code)
    )


def _count(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
