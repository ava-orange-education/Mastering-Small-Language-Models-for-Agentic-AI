"""Thin Mode A handler for a logical-tick continuous batch."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import BATCH_EXPERIMENT_ID
from utm_lab.estimates.continuous_batching_simulation import (
    ContinuousBatch,
    estimate_continuous_batching,
    evaluate_continuous_batching,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = ("total_emitted", "peak_active", "tick_trace", "request_trace")
_SUMMARY = "tick traces, request timestamps, emitted tokens, and peak active count hold"
_FAIL = "the continuous batching simulation failed validation"


class ContinuousBatchingHandler:
    """Run one logical FIFO batch and check the slot accounting."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_continuous_batching(parameters)
        measured = evaluate_continuous_batching(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: ContinuousBatch,
    measured: ContinuousBatch,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != BATCH_EXPERIMENT_ID:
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


def _properties_hold(estimate: ContinuousBatch, measured: ContinuousBatch) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
