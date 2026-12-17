"""Thin Mode A handler for synthetic stream counts and timings."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import STREAM_EXPERIMENT_ID
from utm_lab.estimates.synthetic_stream_metrics import (
    SyntheticStream,
    estimate_synthetic_stream,
    evaluate_synthetic_stream,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "line_count",
    "token_count",
    "time_to_first_line",
    "time_to_first_token",
    "time_to_final_token",
    "close_duration",
    "inter_token_intervals",
)
_SUMMARY = "line and token counts, timings, and inter-token intervals hold"
_FAIL = "the synthetic stream metrics failed validation"


class SyntheticStreamHandler:
    """Measure one supplied stream and check the timing rules."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_synthetic_stream(parameters)
        measured = evaluate_synthetic_stream(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: SyntheticStream,
    measured: SyntheticStream,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != STREAM_EXPERIMENT_ID:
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


def _properties_hold(estimate: SyntheticStream, measured: SyntheticStream) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
