"""Thin Mode A handler for constrained route selection."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import ROUTE_EXPERIMENT_ID
from utm_lab.estimates.constrained_route_selection import (
    RouteSelection,
    estimate_route_selection,
    evaluate_route_selection,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = ("status", "feasible_count", "assessments", "selected_quality")
_SUMMARY = "the feasible route assessments and declaration-order selection hold"
_FAIL = "the constrained route selection failed validation"


class ConstrainedRouteHandler:
    """Select one supplied route and check its ordered assessments."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_route_selection(parameters)
        measured = evaluate_route_selection(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: RouteSelection, measured: RouteSelection) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != ROUTE_EXPERIMENT_ID:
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


def _properties_hold(estimate: RouteSelection, measured: RouteSelection) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
