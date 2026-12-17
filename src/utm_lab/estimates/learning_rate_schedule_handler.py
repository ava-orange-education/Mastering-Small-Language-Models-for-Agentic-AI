"""Thin Mode A handler for the learning-rate schedule diagnostic."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import SCHEDULE_EXPERIMENT_ID
from utm_lab.estimates.learning_rate_schedule import (
    LearningRateResult,
    estimate_learning_rate_schedule,
    learning_rate,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "schedule",
    "total_steps",
    "warmup_steps",
    "query_count",
)
_TOLERANCE = 1e-12


class LearningRateScheduleHandler:
    """Evaluate one admitted query list and check the schedule endpoints."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_learning_rate_schedule(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, parameters))


def _passed_checks(
    estimate: LearningRateResult,
    parameters: dict[str, object],
) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present, parameters)
    summary = (
        "query order, finite nonnegative rates, the configured upper bound, "
        "and applicable endpoint values agree"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != SCHEDULE_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the schedule outputs failed validation",
                    reason=None if complete else "the schedule outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(
    estimate: LearningRateResult,
    present: set[str],
    parameters: dict[str, object],
) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    steps = parameters.get("steps")
    if not isinstance(steps, (list, tuple)) or tuple(steps) != estimate.steps:
        return False
    if estimate.total_steps != parameters.get("total_steps"):
        return False
    if estimate.warmup_steps != parameters.get("warmup_steps"):
        return False
    if estimate.eta_min != parameters.get("eta_min") or estimate.eta_max != parameters.get("eta_max"):
        return False
    if len(estimate.rates) != len(estimate.steps) or len(estimate.steps) == 0:
        return False
    for step, rate in zip(estimate.steps, estimate.rates, strict=True):
        if not math.isfinite(rate) or rate < -_TOLERANCE:
            return False
        if rate > estimate.eta_max + _TOLERANCE:
            return False
        expected = learning_rate(
            step,
            estimate.total_steps,
            estimate.warmup_steps,
            estimate.eta_min,
            estimate.eta_max,
        )
        if not math.isclose(rate, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE):
            return False
        if not _endpoint_holds(estimate, step, rate):
            return False
    return _outputs_match(estimate)


def _endpoint_holds(estimate: LearningRateResult, step: int, rate: float) -> bool:
    total = estimate.total_steps
    warmup = estimate.warmup_steps
    if warmup > 0 and step == 0:
        return rate == 0.0
    if warmup > 0 and step == warmup:
        return rate == estimate.eta_max
    if warmup < total and step == total:
        return rate == estimate.eta_min
    if warmup == 0 and step == 0:
        return rate == estimate.eta_max
    if warmup == total and step == total:
        return rate == estimate.eta_max
    return True


def _outputs_match(estimate: LearningRateResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    schedule = outputs["schedule"]
    if schedule.table is None or len(schedule.table.rows) != len(estimate.steps):
        return False
    for row, step, rate in zip(schedule.table.rows, estimate.steps, estimate.rates, strict=True):
        if tuple(cell.value for cell in row) != (step, rate):
            return False
        if any(cell.state != "finite" for cell in row):
            return False
    counts = {
        "total_steps": estimate.total_steps,
        "warmup_steps": estimate.warmup_steps,
        "query_count": len(estimate.steps),
    }
    for output_id, expected in counts.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.state != "finite" or scalar.value != expected:
            return False
    return True
