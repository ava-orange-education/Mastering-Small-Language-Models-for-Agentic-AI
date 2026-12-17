"""Thin Mode A handler for synthetic additive worker capacity."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import WORKER_EXPERIMENT_ID
from utm_lab.estimates.worker_capacity_sizing import (
    WorkerCapacityEstimate,
    estimate_worker_capacity,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_BASIS = 10_000
_REQUIRED_OUTPUTS = (
    "capacity",
    "utilization",
    "stable",
    "target_met",
    "strict_minimum_workers",
    "target_minimum_workers",
)
_SUMMARY = (
    "additive capacity, utilization, strict stability, exact target comparison, "
    "and both minimum-worker calculations hold"
)


class WorkerCapacityHandler:
    """Size one homogeneous worker pool and check the exact capacity contract."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_worker_capacity(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: WorkerCapacityEstimate) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != WORKER_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the worker capacity estimate failed validation",
                    reason=None if complete else "the worker capacity estimate failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: WorkerCapacityEstimate) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    capacity = estimate.worker_count * estimate.service_rate_per_worker
    if estimate.capacity != capacity:
        return False
    if estimate.utilization != estimate.arrival_rate / capacity:
        return False
    if estimate.stable != (estimate.arrival_rate < capacity):
        return False
    scaled_arrival = _BASIS * estimate.arrival_rate
    if estimate.target_met != (scaled_arrival <= estimate.target_utilization_bps * capacity):
        return False
    strict_minimum = estimate.arrival_rate // estimate.service_rate_per_worker + 1
    if estimate.strict_minimum_workers != strict_minimum:
        return False
    denominator = estimate.service_rate_per_worker * estimate.target_utilization_bps
    target_minimum = max(1, _ceil_div(scaled_arrival, denominator))
    if estimate.target_minimum_workers != target_minimum:
        return False
    return _outputs_match(estimate)


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _outputs_match(estimate: WorkerCapacityEstimate) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    utilization = outputs["utilization"].scalar
    if utilization is None or utilization.state != "finite" or utilization.value != estimate.utilization:
        return False
    return (
        _count(outputs["capacity"].scalar, estimate.capacity)
        and _count(outputs["stable"].scalar, 1 if estimate.stable else 0)
        and _count(outputs["target_met"].scalar, 1 if estimate.target_met else 0)
        and _count(outputs["strict_minimum_workers"].scalar, estimate.strict_minimum_workers)
        and _count(outputs["target_minimum_workers"].scalar, estimate.target_minimum_workers)
    )


def _count(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
