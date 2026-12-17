"""Thin Mode A handler for a caller-supplied latency summary."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import LATENCY_SUMMARY_EXPERIMENT_ID
from utm_lab.estimates.supplied_latency_summary import (
    SuppliedLatencyResult,
    _mean,
    _median,
    _nearest_rank,
    estimate_supplied_latency_summary,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_TOLERANCE = 1e-12
_REQUIRED_OUTPUTS = (
    "samples",
    "sample_count",
    "mean",
    "median",
    "p95_rank",
    "p95",
)


class SuppliedLatencySummaryHandler:
    """Summarize supplied durations and check them against the samples."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_supplied_latency_summary(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: SuppliedLatencyResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "sample order, exact count, finite statistics, percentile rank, "
        "and consistency with the supplied samples hold"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != LATENCY_SUMMARY_EXPERIMENT_ID:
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
                    expected_summary=summary,
                    actual_summary=summary if complete else "the latency outputs failed validation",
                    reason=None if complete else "the latency outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: SuppliedLatencyResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    count = len(estimate.samples)
    if estimate.sample_count != count or count < 1:
        return False
    if not _samples_match(estimate):
        return False
    rank, percentile = _nearest_rank(estimate.samples)
    mean = _mean(estimate.samples)
    median = _median(estimate.samples)
    if rank != estimate.p95_rank or not 1 <= rank <= count:
        return False
    if rank != (95 * count + 99) // 100:
        return False
    values = (estimate.mean, estimate.median, estimate.p95, mean, median, percentile)
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        return False
    return (
        _close(estimate.mean, mean)
        and _close(estimate.median, median)
        and _close(estimate.p95, percentile)
        and _outputs_match(estimate)
    )


def _samples_match(estimate: SuppliedLatencyResult) -> bool:
    outputs = {output.output_id: output for output in estimate.outputs}
    table = outputs["samples"].table
    if table is None or len(table.rows) != len(estimate.samples):
        return False
    for index, (row, sample) in enumerate(zip(table.rows, estimate.samples, strict=True), start=1):
        if row[0].value != index or row[1].value != sample:
            return False
    return True


def _outputs_match(estimate: SuppliedLatencyResult) -> bool:
    outputs = {output.output_id: output for output in estimate.outputs}
    expected = {
        "sample_count": estimate.sample_count,
        "mean": estimate.mean,
        "median": estimate.median,
        "p95_rank": estimate.p95_rank,
        "p95": estimate.p95,
    }
    for output_id, value in expected.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.value != value:
            return False
    return True


def _close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)
