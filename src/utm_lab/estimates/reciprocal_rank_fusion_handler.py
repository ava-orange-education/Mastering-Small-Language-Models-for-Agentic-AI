"""Thin Mode A handler for reciprocal rank fusion."""

import math
from fractions import Fraction

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import FUSION_EXPERIMENT_ID
from utm_lab.estimates.reciprocal_rank_fusion import (
    FusionResult,
    _accumulate,
    estimate_reciprocal_rank_fusion,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "ranking",
    "contributions",
    "list_count",
    "placement_count",
    "unique_id_count",
)
_SUMMARY = (
    "contribution alignment, exact counts, rational score accumulation, "
    "deterministic ranking, exact tie resolution, contiguous one-based fused "
    "ranks, and finite numeric scores hold"
)
_TOLERANCE = 1e-12


class ReciprocalRankFusionHandler:
    """Fuse one bounded collection of rankings and check the evidence."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_reciprocal_rank_fusion(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: FusionResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != FUSION_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the fusion outputs failed validation",
                    reason=None if complete else "the fusion outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: FusionResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    placements = sum(len(items) for items in estimate.ranked_lists)
    unique = len({identifier for items in estimate.ranked_lists for identifier in items})
    if (
        estimate.list_count != len(estimate.ranked_lists)
        or estimate.placement_count != placements
        or estimate.unique_id_count != unique
        or len(estimate.rows) != unique
    ):
        return False
    if not _rows_hold(estimate):
        return False
    return _outputs_match(estimate)


def _rows_hold(estimate: FusionResult) -> bool:
    scores, contributions = _accumulate(estimate.ranked_lists, estimate.k)
    ordered = sorted(scores, key=lambda identifier: (-scores[identifier], identifier))
    if [row.canonical_id for row in estimate.rows] != ordered:
        return False
    for index, row in enumerate(estimate.rows, start=1):
        if row.rank != index or not math.isfinite(row.score):
            return False
        expected = scores[row.canonical_id]
        if type(expected) is not Fraction:
            return False
        if not math.isclose(row.score, float(expected), rel_tol=_TOLERANCE, abs_tol=_TOLERANCE):
            return False
        if row.contributions != contributions[row.canonical_id]:
            return False
        indexes = [item.list_index for item in row.contributions]
        if indexes != sorted(indexes):
            return False
    return True


def _outputs_match(estimate: FusionResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    ranking = outputs["ranking"].table
    contributions = outputs["contributions"].table
    if ranking is None or contributions is None:
        return False
    if len(ranking.rows) != estimate.unique_id_count:
        return False
    for table_row, ranked in zip(ranking.rows, estimate.rows, strict=True):
        if table_row[1].reason_code != ranked.canonical_id:
            return False
        if (table_row[0].value, table_row[2].value) != (ranked.rank, ranked.score):
            return False
    flat = [
        (row.rank, row.canonical_id, item.list_index, item.rank)
        for row in estimate.rows
        for item in row.contributions
    ]
    if len(contributions.rows) != len(flat):
        return False
    for table_row, expected in zip(contributions.rows, flat, strict=True):
        if table_row[1].reason_code != expected[1]:
            return False
        if (table_row[0].value, table_row[2].value, table_row[3].value) != (
            expected[0],
            expected[2],
            expected[3],
        ):
            return False
    return (
        _scalar(outputs["list_count"].scalar, estimate.list_count)
        and _scalar(outputs["placement_count"].scalar, estimate.placement_count)
        and _scalar(outputs["unique_id_count"].scalar, estimate.unique_id_count)
    )


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
