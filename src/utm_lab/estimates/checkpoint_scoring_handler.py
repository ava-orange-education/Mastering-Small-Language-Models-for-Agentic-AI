"""Thin Mode A handler for checkpoint scoring comparison."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import CHECKPOINT_EXPERIMENT_ID
from utm_lab.estimates.checkpoint_scoring import (
    CheckpointScoringResult,
    estimate_checkpoint_scoring,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "correct_counts",
    "checkpoint_scores",
    "adjacent_changes",
    "checkpoint_count",
    "item_count",
    "substeps",
)


class CheckpointScoringHandler:
    """Map one admitted outcome matrix onto both scoring rules."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_checkpoint_scoring(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: CheckpointScoringResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = "integer counts, denominators, fractions in [0, 1], and signed interval changes agree"
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != CHECKPOINT_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the checkpoint outputs failed validation",
                    reason=None if complete else "the checkpoint outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: CheckpointScoringResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    checkpoints = len(estimate.steps)
    if checkpoints < 2 or len(estimate.counts) != checkpoints:
        return False
    items = len(estimate.counts[0])
    if items < 1 or estimate.all_denominator != items:
        return False
    if estimate.partial_denominator != items * estimate.substeps or estimate.substeps < 1:
        return False
    if len(estimate.intervals) != checkpoints - 1:
        return False
    if not _tables_match(estimate, checkpoints, items):
        return False
    for index, row in enumerate(estimate.counts):
        if len(row) != items:
            return False
        if any(type(count) is not int or count < 0 or count > estimate.substeps for count in row):
            return False
        if estimate.partial_numerators[index] != sum(row):
            return False
        if estimate.all_numerators[index] != sum(1 for count in row if count == estimate.substeps):
            return False
        partial = estimate.partial_numerators[index] / estimate.partial_denominator
        exact = estimate.all_numerators[index] / items
        if not _fraction(estimate.partial_fractions[index], partial):
            return False
        if not _fraction(estimate.all_fractions[index], exact):
            return False
    for index, interval in enumerate(estimate.intervals):
        if interval.start_step != estimate.steps[index] or interval.end_step != estimate.steps[index + 1]:
            return False
        partial_change = estimate.partial_fractions[index + 1] - estimate.partial_fractions[index]
        exact_change = estimate.all_fractions[index + 1] - estimate.all_fractions[index]
        if not math.isfinite(interval.partial_change) or not math.isfinite(interval.all_correct_change):
            return False
        if abs(interval.partial_change - partial_change) > 1e-12 + 1e-12 * abs(partial_change):
            return False
        if abs(interval.all_correct_change - exact_change) > 1e-12 + 1e-12 * abs(exact_change):
            return False
    return True


def _tables_match(estimate: CheckpointScoringResult, checkpoints: int, items: int) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    counts = outputs["correct_counts"].table
    scores = outputs["checkpoint_scores"].table
    changes = outputs["adjacent_changes"].table
    if counts is None or scores is None or changes is None:
        return False
    return (
        len(counts.rows) == checkpoints * items
        and len(scores.rows) == checkpoints
        and len(changes.rows) == checkpoints - 1
    )


def _fraction(actual: float, expected: float) -> bool:
    return math.isfinite(actual) and 0.0 <= actual <= 1.0 and abs(actual - expected) <= 1e-12
