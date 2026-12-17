"""Thin Mode A handler for a synthetic slice error-rate comparison."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import SLICE_EXPERIMENT_ID
from utm_lab.estimates.slice_error_rate_comparison import (
    SliceErrorRates,
    estimate_slice_error_rates,
    evaluate_slice_error_rates,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "slice_rates",
    "pooled_error_count",
    "pooled_sample_count",
    "pooled_rate",
    "rate_spread",
)
_SUMMARY = "ordered slice rates, the pooled rate, and the rate spread hold"
_FAIL = "the slice error rate comparison failed validation"


class SliceErrorRateHandler:
    """Compare one supplied fixture and check the exact count ratios."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_slice_error_rates(parameters)
        measured = evaluate_slice_error_rates(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: SliceErrorRates,
    measured: SliceErrorRates,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != SLICE_EXPERIMENT_ID:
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


def _properties_hold(estimate: SliceErrorRates, measured: SliceErrorRates) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
