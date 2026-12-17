"""Thin Mode A handler for bounded proposal validation."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import VALIDATION_EXPERIMENT_ID
from utm_lab.estimates.bounded_proposal_validation import (
    ProposalValidation,
    estimate_proposal_validation,
    evaluate_proposal_validation,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "status",
    "stop_code",
    "attempt_count",
    "rejection_count",
    "selected_value",
    "attempt_index",
    "trace",
)
_SUMMARY = "the first valid proposal or the exhaustion trace holds"
_FAIL = "the bounded proposal validation failed validation"


class BoundedProposalValidationHandler:
    """Validate one supplied stream and check its attempt trace."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_proposal_validation(parameters)
        measured = evaluate_proposal_validation(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: ProposalValidation,
    measured: ProposalValidation,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != VALIDATION_EXPERIMENT_ID:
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


def _properties_hold(estimate: ProposalValidation, measured: ProposalValidation) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
