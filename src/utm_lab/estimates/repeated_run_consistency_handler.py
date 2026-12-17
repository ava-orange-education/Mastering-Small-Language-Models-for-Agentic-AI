"""Thin Mode A handler for repeated-run consistency."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import CONSISTENCY_EXPERIMENT_ID
from utm_lab.estimates.repeated_run_consistency import (
    RunConsistency,
    estimate_run_consistency,
    evaluate_run_consistency,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "run_count",
    "pair_count",
    "numerator",
    "denominator",
    "consistency",
    "similarities",
)
_SUMMARY = "canonical pair similarities and the group consistency score hold"
_FAIL = "the repeated-run consistency estimate failed validation"


class RepeatedRunHandler:
    """Score one supplied similarity group and check its canonical order."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_run_consistency(parameters)
        measured = evaluate_run_consistency(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: RunConsistency, measured: RunConsistency) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != CONSISTENCY_EXPERIMENT_ID:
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


def _properties_hold(estimate: RunConsistency, measured: RunConsistency) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
