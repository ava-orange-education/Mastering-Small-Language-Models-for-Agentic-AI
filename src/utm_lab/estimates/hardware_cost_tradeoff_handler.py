"""Thin Mode A handler for the hardware cost tradeoff."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import HARDWARE_EXPERIMENT_ID
from utm_lab.estimates.hardware_cost_tradeoff import (
    HardwareTradeoff,
    estimate_hardware_tradeoff,
    evaluate_hardware_tradeoff,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "status",
    "design_count",
    "numerators",
    "objectives",
    "terms",
    "frontier",
    "selected_objective",
)
_SUMMARY = "the diagnostic scores, admissible frontier, and exact-score selection hold"
_FAIL = "the hardware cost tradeoff failed validation"


class HardwareTradeoffHandler:
    """Score one supplied design set and check its frontier selection."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_hardware_tradeoff(parameters)
        measured = evaluate_hardware_tradeoff(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: HardwareTradeoff,
    measured: HardwareTradeoff,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != HARDWARE_EXPERIMENT_ID:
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


def _properties_hold(estimate: HardwareTradeoff, measured: HardwareTradeoff) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
