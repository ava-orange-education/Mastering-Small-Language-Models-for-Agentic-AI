"""Thin Mode A handler for induction pattern completion."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import INDUCTION_EXPERIMENT_ID
from utm_lab.estimates.induction_pattern import (
    InductionPatternResult,
    estimate_induction_pattern,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "match_evidence",
    "candidates",
    "selection",
    "status",
    "query",
    "length",
)
_NO_MATCH = "no_match"


class InductionPatternHandler:
    """Map one admitted token sequence onto recency and frequency."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_induction_pattern(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: InductionPatternResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "ordered evidence, successor alignment, support counts, "
        "and recency or an absent no_match selection agree"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != INDUCTION_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the pattern outputs failed validation",
                    reason=None if complete else "the pattern outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: InductionPatternResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.query != estimate.tokens[-1] or len(estimate.tokens) < 1:
        return False
    if not _tables_match(estimate):
        return False
    if not estimate.evidence:
        return (
            estimate.status == _NO_MATCH
            and estimate.candidates == ()
            and estimate.recency_id is None
            and estimate.frequency_id is None
            and _absent(estimate)
        )
    if estimate.status != "matched" or estimate.recency_id is None or estimate.frequency_id is None:
        return False
    support: dict[int, int] = {}
    latest: dict[int, int] = {}
    order: list[int] = []
    previous = -1
    for match, successor_position, successor in estimate.evidence:
        if match <= previous or successor_position != match + 1:
            return False
        if match >= len(estimate.tokens) - 1 or estimate.tokens[match] != estimate.query:
            return False
        if estimate.tokens[successor_position] != successor:
            return False
        previous = match
        if successor not in support:
            order.append(successor)
            support[successor] = 0
        support[successor] += 1
        latest[successor] = match
    expected = tuple((token, support[token], latest[token]) for token in order)
    if estimate.candidates != expected:
        return False
    recency = max(order, key=lambda token: latest[token])
    frequency = max(order, key=lambda token: (support[token], latest[token]))
    return estimate.recency_id == recency and estimate.frequency_id == frequency and _present(estimate)


def _tables_match(estimate: InductionPatternResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    evidence = outputs["match_evidence"].table
    candidates = outputs["candidates"].table
    selection = outputs["selection"].table
    status = outputs["status"].table
    if evidence is None or candidates is None or selection is None or status is None:
        return False
    return (
        len(evidence.rows) == len(estimate.evidence)
        and len(candidates.rows) == len(estimate.candidates)
        and len(selection.rows) == 1
        and len(status.rows) == 1
    )


def _absent(estimate: InductionPatternResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    selection = outputs["selection"].table
    status = outputs["status"].table
    if selection is None or status is None:
        return False
    cells = (*selection.rows[0], status.rows[0][0])
    return all(
        cell.state == "unavailable" and cell.value is None and cell.reason_code == _NO_MATCH
        for cell in cells
    )


def _present(estimate: InductionPatternResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    selection = outputs["selection"].table
    status = outputs["status"].table
    if selection is None or status is None or estimate.recency_id is None:
        return False
    recency, frequency = selection.rows[0]
    return (
        recency.state == "finite"
        and recency.value == estimate.recency_id
        and frequency.state == "finite"
        and frequency.value == estimate.frequency_id
        and status.rows[0][0].state == "finite"
        and status.rows[0][0].value == len(estimate.evidence)
    )
