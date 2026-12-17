"""Thin Mode A handler for exhaustive cosine top-k ranking."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import COSINE_EXPERIMENT_ID
from utm_lab.estimates.cosine_top_k_ranking import (
    CosineRankingResult,
    estimate_cosine_ranking,
    score_candidates,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = ("ranking", "candidate_count", "scored_count", "returned_count")
_SUMMARY = (
    "candidate identity, exhaustive scoring counts, finite cosine scores within "
    "numerical tolerance of [-1,1], descending ranking, stable ties, contiguous "
    "one-based ranks, and exact top-k output size hold"
)
_TOLERANCE = 1e-12


class CosineTopKHandler:
    """Rank one bounded candidate collection and check the top-k evidence."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_cosine_ranking(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: CosineRankingResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != COSINE_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the ranking outputs failed validation",
                    reason=None if complete else "the ranking outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: CosineRankingResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    count = len(estimate.candidate_ids)
    returned = min(estimate.k, count)
    if (
        estimate.candidate_count != count
        or estimate.scored_count != count
        or estimate.returned_count != returned
        or len(estimate.rows) != returned
    ):
        return False
    if not _rows_hold(estimate):
        return False
    return _outputs_match(estimate)


def _rows_hold(estimate: CosineRankingResult) -> bool:
    scored = score_candidates(
        estimate.query,
        estimate.candidate_ids,
        estimate.candidate_vectors,
    )
    if len(scored) != estimate.scored_count:
        return False
    order = {candidate_id: index for index, candidate_id in enumerate(estimate.candidate_ids)}
    previous_score: float | None = None
    previous_index = -1
    for row in estimate.rows:
        if row.candidate_id not in order:
            return False
        if row.rank < 1 or not math.isfinite(row.cosine):
            return False
        if row.cosine < -1.0 - _TOLERANCE or row.cosine > 1.0 + _TOLERANCE:
            return False
        expected = scored[order[row.candidate_id]][1]
        if not math.isclose(row.cosine, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE):
            return False
        if previous_score is not None and row.cosine > previous_score:
            return False
        if previous_score is not None and row.cosine == previous_score and order[row.candidate_id] < previous_index:
            return False
        previous_score = row.cosine
        previous_index = order[row.candidate_id]
    ranks = [row.rank for row in estimate.rows]
    return ranks == list(range(1, estimate.returned_count + 1))


def _outputs_match(estimate: CosineRankingResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    ranking = outputs["ranking"].table
    if ranking is None or len(ranking.rows) != estimate.returned_count:
        return False
    for row, ranked in zip(ranking.rows, estimate.rows, strict=True):
        identity = row[1]
        if identity.reason_code != ranked.candidate_id:
            return False
        if (row[0].value, row[2].value) != (ranked.rank, ranked.cosine):
            return False
    return (
        _scalar(outputs["candidate_count"].scalar, estimate.candidate_count)
        and _scalar(outputs["scored_count"].scalar, estimate.scored_count)
        and _scalar(outputs["returned_count"].scalar, estimate.returned_count)
    )


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
