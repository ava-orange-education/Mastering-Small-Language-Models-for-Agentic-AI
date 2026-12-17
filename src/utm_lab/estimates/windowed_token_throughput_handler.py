"""Thin Mode A handler for windowed synthetic token throughput."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import THROUGHPUT_EXPERIMENT_ID
from utm_lab.estimates.windowed_token_throughput import (
    WindowedThroughput,
    estimate_windowed_throughput,
    evaluate_windowed_throughput,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = ("duration_ms", "token_count", "tokens_per_second", "request_counts")
_SUMMARY = "duration, per-request counts, aggregate tokens, and tokens per second hold"
_FAIL = "the windowed token throughput diagnostic failed validation"


class WindowedThroughputHandler:
    """Count one half-open window and check the token rate."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_windowed_throughput(parameters)
        measured = evaluate_windowed_throughput(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: WindowedThroughput,
    measured: WindowedThroughput,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != THROUGHPUT_EXPERIMENT_ID:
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


def _properties_hold(estimate: WindowedThroughput, measured: WindowedThroughput) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
