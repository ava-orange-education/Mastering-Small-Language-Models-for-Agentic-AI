"""Thin Mode A handler for synthetic feedback coverage and drift."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import FEEDBACK_EXPERIMENT_ID
from utm_lab.estimates.feedback_coverage_drift import (
    FeedbackCoverage,
    estimate_feedback_coverage,
    evaluate_feedback_coverage,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "baseline_observed",
    "baseline_total",
    "current_observed",
    "current_total",
    "baseline_correction_rate",
    "current_correction_rate",
    "baseline_coverage",
    "current_coverage",
    "total_variation",
)
_SUMMARY = "window counts, coverage, correction rates, and total variation hold"
_FAIL = "the feedback coverage drift diagnostic failed validation"


class FeedbackCoverageHandler:
    """Compare two synthetic windows and check the denominator rules."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_feedback_coverage(parameters)
        measured = evaluate_feedback_coverage(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: FeedbackCoverage,
    measured: FeedbackCoverage,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != FEEDBACK_EXPERIMENT_ID:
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
                    evidence_reference=estimate.evidence if complete else None,
                    reason=None if complete else _FAIL,
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: FeedbackCoverage, measured: FeedbackCoverage) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
