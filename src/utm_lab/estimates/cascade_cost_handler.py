"""Thin Mode A handler for expected cascade cost."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import CASCADE_EXPERIMENT_ID
from utm_lab.estimates.cascade_cost import estimate_cascade_cost
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "expected_route_counts",
    "expected_cost_per_request",
    "expected_total_cost",
)


class CascadeCostHandler:
    """Map one admitted cascade request onto the analytical estimator."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_cascade_cost(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate.outputs))


def _passed_checks(outputs: tuple[object, ...]) -> tuple[CheckEvidence, ...]:
    present = {getattr(output, "output_id", None) for output in outputs}
    complete = all(output_id in present for output_id in _REQUIRED_OUTPUTS)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != CASCADE_EXPERIMENT_ID:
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
                    expected_summary="the analytical cascade cost outputs are present",
                    actual_summary="the analytical cascade cost outputs are present"
                    if complete
                    else "the cascade cost outputs are missing",
                    reason=None if complete else "the cascade cost outputs are missing",
                )
            )
    return tuple(evidence)
