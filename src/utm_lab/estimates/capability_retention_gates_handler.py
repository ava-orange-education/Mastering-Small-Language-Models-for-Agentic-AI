"""Thin Mode A handler for capability retention and acceptance gates."""

import math
from collections.abc import Sequence

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import CAPABILITY_EXPERIMENT_ID
from utm_lab.estimates.capability_retention_gates import (
    CapabilityRetentionResult,
    estimate_capability_retention,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_TOLERANCE = 1e-12
_NONPOSITIVE = "nonpositive_baseline"
_NO_ELIGIBLE = "no_eligible_retention"
_REQUIRED_OUTPUTS = (
    "differences",
    "retentions",
    "tiny_baselines",
    "eligible_count",
    "mean_retention",
    "target_gain",
    "target_gate",
    "retention_gate",
    "behavior_gate",
    "overall_pass",
)


class CapabilityRetentionHandler:
    """Evaluate retention gates and check the diagnostic relationships."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_capability_retention(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: CapabilityRetentionResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "component alignment, signed differences, retention eligibility, "
        "tiny-baseline flags, mean reduction, target gain, and gate consistency hold"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != CAPABILITY_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the retention outputs failed validation",
                    reason=None if complete else "the retention outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: CapabilityRetentionResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    count = len(estimate.base_scores)
    if not (
        count
        == len(estimate.adapted_scores)
        == len(estimate.differences)
        == len(estimate.retentions)
        == len(estimate.tiny_baseline)
    ):
        return False
    available: list[float] = []
    for index, base_score in enumerate(estimate.base_scores):
        adapted_score = estimate.adapted_scores[index]
        if not _close(estimate.differences[index], adapted_score - base_score):
            return False
        if not math.isfinite(estimate.differences[index]):
            return False
        retention = estimate.retentions[index]
        if base_score <= 0:
            if retention is not None or estimate.retention_reasons[index] != _NONPOSITIVE:
                return False
            if estimate.tiny_baseline[index]:
                return False
            continue
        if retention is None or estimate.retention_reasons[index] is not None:
            return False
        if not _close(retention, 100.0 * adapted_score / base_score):
            return False
        if estimate.tiny_baseline[index] != (base_score < estimate.tiny_threshold):
            return False
        available.append(retention)
    if estimate.eligible_count != len(available):
        return False
    if available:
        if estimate.mean_retention is None or estimate.mean_reason is not None:
            return False
        if not _close(estimate.mean_retention, math.fsum(available) / len(available)):
            return False
    elif estimate.mean_retention is not None or estimate.mean_reason != _NO_ELIGIBLE:
        return False
    if not _close(estimate.target_gain, estimate.adapted_target - estimate.base_target):
        return False
    target_gate = estimate.target_gain >= estimate.minimum_target_gain
    retention_gate = (
        estimate.mean_retention is not None
        and estimate.mean_retention >= estimate.minimum_retention
    )
    if estimate.target_gate is not target_gate or estimate.retention_gate is not retention_gate:
        return False
    if estimate.behavior_gate is not estimate.required_behavior:
        return False
    overall = estimate.target_gate and estimate.retention_gate and estimate.behavior_gate
    if estimate.overall_pass is not overall:
        return False
    return _outputs_match(estimate)


def _outputs_match(estimate: CapabilityRetentionResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    if not _series_matches(outputs["differences"].table, estimate.differences):
        return False
    if not _retention_matches(outputs["retentions"].table, estimate):
        return False
    if not _flag_matches(outputs["tiny_baselines"].table, estimate.tiny_baseline):
        return False
    mean = outputs["mean_retention"].table
    if mean is None or len(mean.rows) != 1:
        return False
    if not _tagged_matches(mean.rows[0][0], estimate.mean_retention, estimate.mean_reason):
        return False
    return (
        _scalar_matches(outputs["eligible_count"].scalar, estimate.eligible_count)
        and _scalar_matches(outputs["target_gain"].scalar, estimate.target_gain)
        and _scalar_matches(outputs["target_gate"].scalar, 1 if estimate.target_gate else 0)
        and _scalar_matches(outputs["retention_gate"].scalar, 1 if estimate.retention_gate else 0)
        and _scalar_matches(outputs["behavior_gate"].scalar, 1 if estimate.behavior_gate else 0)
        and _scalar_matches(outputs["overall_pass"].scalar, 1 if estimate.overall_pass else 0)
    )


def _series_matches(table: object, values: Sequence[float]) -> bool:
    rows = getattr(table, "rows", None)
    if rows is None or len(rows) != len(values):
        return False
    return all(
        row[0].value == index and _close(row[1].value, values[index])
        for index, row in enumerate(rows)
    )


def _retention_matches(table: object, estimate: CapabilityRetentionResult) -> bool:
    rows = getattr(table, "rows", None)
    if rows is None or len(rows) != len(estimate.retentions):
        return False
    return all(
        row[0].value == index
        and _tagged_matches(row[1], estimate.retentions[index], estimate.retention_reasons[index])
        for index, row in enumerate(rows)
    )


def _flag_matches(table: object, flags: Sequence[bool]) -> bool:
    rows = getattr(table, "rows", None)
    if rows is None or len(rows) != len(flags):
        return False
    return all(
        row[0].value == index and row[1].value == (1 if flags[index] else 0)
        for index, row in enumerate(rows)
    )


def _tagged_matches(cell: object, value: float | None, reason: str | None) -> bool:
    if value is None:
        return cell.state == "unavailable" and cell.value is None and cell.reason_code == reason
    return cell.state == "finite" and _close(cell.value, value)


def _scalar_matches(cell: object, value: float) -> bool:
    return cell is not None and cell.state == "finite" and _close(cell.value, value)


def _close(left: object, right: object) -> bool:
    if type(left) is int and type(right) is int:
        return left == right
    if type(left) not in {int, float} or type(right) not in {int, float}:
        return False
    return math.isclose(float(left), float(right), rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)
