"""Thin Mode A handler for an analytical cache-path mean latency estimate."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import CACHE_EXPERIMENT_ID
from utm_lab.estimates.cache_latency_budget import (
    CacheLatencyEstimate,
    estimate_cache_latency,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_DENOMINATOR = 10_000
_REQUIRED_OUTPUTS = (
    "numerator",
    "denominator",
    "estimated_mean_ms",
    "target_met",
    "feasible",
    "feasible_interval",
)
_SUMMARY = (
    "exact numerator accounting, analytical mean consistency, exact current-rate "
    "feasibility, feasible-interval boundaries, and the infeasible-result "
    "representation hold"
)


class CacheLatencyHandler:
    """Estimate one synthetic cache path and check the exact target contract."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_cache_latency(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: CacheLatencyEstimate) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != CACHE_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the cache latency budget failed validation",
                    reason=None if complete else "the cache latency budget failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: CacheLatencyEstimate) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    numerator = estimate.hit_bps * estimate.hit_ms + (_DENOMINATOR - estimate.hit_bps) * estimate.miss_ms
    if estimate.numerator != numerator or estimate.denominator != _DENOMINATOR:
        return False
    if estimate.estimated_mean_ms != numerator / _DENOMINATOR:
        return False
    if estimate.target_met != (numerator <= _DENOMINATOR * estimate.target_ms):
        return False
    if not _interval_holds(estimate):
        return False
    return _outputs_match(estimate)


def _interval_holds(estimate: CacheLatencyEstimate) -> bool:
    hit_ms = estimate.hit_ms
    miss_ms = estimate.miss_ms
    target_ms = estimate.target_ms
    lower = estimate.lower_bps
    upper = estimate.upper_bps
    if hit_ms == miss_ms:
        if hit_ms <= target_ms:
            return lower == 0 and upper == _DENOMINATOR
        return lower is None and upper is None
    if hit_ms < miss_ms:
        if lower is None or upper is None:
            return not _meets(hit_ms, miss_ms, _DENOMINATOR, target_ms)
        if upper != _DENOMINATOR or not 0 <= lower <= _DENOMINATOR:
            return False
        if not _meets(hit_ms, miss_ms, lower, target_ms):
            return False
        return lower == 0 or not _meets(hit_ms, miss_ms, lower - 1, target_ms)
    if lower is None or upper is None:
        return not _meets(hit_ms, miss_ms, 0, target_ms)
    if lower != 0 or not 0 <= upper <= _DENOMINATOR:
        return False
    if not _meets(hit_ms, miss_ms, upper, target_ms):
        return False
    return upper == _DENOMINATOR or not _meets(hit_ms, miss_ms, upper + 1, target_ms)


def _meets(hit_ms: int, miss_ms: int, hit_bps: int, target_ms: int) -> bool:
    numerator = hit_bps * hit_ms + (_DENOMINATOR - hit_bps) * miss_ms
    return numerator <= _DENOMINATOR * target_ms


def _outputs_match(estimate: CacheLatencyEstimate) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    if not _count(outputs["numerator"].scalar, estimate.numerator):
        return False
    if not _count(outputs["denominator"].scalar, _DENOMINATOR):
        return False
    mean = outputs["estimated_mean_ms"].scalar
    if mean is None or mean.state != "finite" or mean.value != estimate.estimated_mean_ms:
        return False
    if not _count(outputs["target_met"].scalar, 1 if estimate.target_met else 0):
        return False
    table = outputs["feasible_interval"].table
    if table is None:
        return False
    if estimate.lower_bps is None or estimate.upper_bps is None:
        return _count(outputs["feasible"].scalar, 0) and table.rows == ()
    if len(table.rows) != 1:
        return False
    row = table.rows[0]
    return (
        _count(outputs["feasible"].scalar, 1)
        and row[0].value == estimate.lower_bps
        and row[1].value == estimate.upper_bps
    )


def _count(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
