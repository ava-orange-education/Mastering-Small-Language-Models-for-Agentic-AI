"""Thin Mode A handler for constrained synthetic policy selection."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import SELECTION_EXPERIMENT_ID
from utm_lab.estimates.constrained_policy_selection import (
    PolicySelection,
    estimate_policy_selection,
    evaluate_policy_selection,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = ("status", "feasible_count", "assessments", "selected_utility")
_SUMMARY = "ordered feasibility, the feasible count, and the selected utility hold"
_FAIL = "the constrained policy selection failed validation"


class ConstrainedPolicyHandler:
    """Select one fixture policy and check the ordered assessments."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_policy_selection(parameters)
        measured = evaluate_policy_selection(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: PolicySelection,
    measured: PolicySelection,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != SELECTION_EXPERIMENT_ID:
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


def _properties_hold(estimate: PolicySelection, measured: PolicySelection) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
