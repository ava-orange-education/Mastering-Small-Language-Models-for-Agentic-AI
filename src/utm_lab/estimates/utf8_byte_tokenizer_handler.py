"""Thin Mode A handler for the UTF-8 byte tokenizer diagnostic."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import UTF8_EXPERIMENT_ID
from utm_lab.estimates.utf8_byte_tokenizer import (
    Utf8TokenizerResult,
    estimate_utf8_byte_tokenizer,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "byte_ids",
    "term_measurements",
    "unweighted_mean",
    "weighted_ratio",
    "warning",
    "term_count",
)
_ZERO_CODE_POINTS = "zero_code_point_denominator"


class Utf8ByteTokenizerHandler:
    """Map one admitted term list onto the UTF-8 byte baseline."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_utf8_byte_tokenizer(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: Utf8TokenizerResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "term order, byte ids in [0, 255], counts, strict round trips, "
        "and the weighted ratio or its unavailable reason agree"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != UTF8_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the tokenizer outputs failed validation",
                    reason=None if complete else "the tokenizer outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: Utf8TokenizerResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    count = len(estimate.terms)
    if len(estimate.byte_ids) != count or len(estimate.ratios) != count:
        return False
    if not estimate.sequence_round_trip:
        return False
    for term, row, points, tokens, ratio, round_trip in zip(
        estimate.terms,
        estimate.byte_ids,
        estimate.code_point_counts,
        estimate.token_counts,
        estimate.ratios,
        estimate.round_trips,
        strict=True,
    ):
        if not round_trip or bytes(row).decode("utf-8") != term:
            return False
        if any(type(byte_id) is not int or byte_id < 0 or byte_id > 255 for byte_id in row):
            return False
        if points != len(term) or tokens != len(row):
            return False
        expected = tokens / max(1, points)
        if abs(ratio - expected) > 1e-12 + 1e-12 * abs(expected):
            return False
    expected_mean = sum(estimate.ratios) / count if count else 0.0
    if abs(estimate.unweighted_mean - expected_mean) > 1e-12 + 1e-12 * abs(expected_mean):
        return False
    if estimate.warning is not (estimate.unweighted_mean > 0.50):
        return False
    point_total = sum(estimate.code_point_counts)
    if point_total == 0:
        if estimate.weighted_ratio is not None or estimate.weighted_reason != _ZERO_CODE_POINTS:
            return False
    else:
        expected_weighted = sum(estimate.token_counts) / point_total
        if estimate.weighted_ratio is None or estimate.weighted_reason is not None:
            return False
        if abs(estimate.weighted_ratio - expected_weighted) > 1e-12 + 1e-12 * abs(expected_weighted):
            return False
    return _tables_match(estimate)


def _tables_match(estimate: Utf8TokenizerResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    byte_ids = outputs["byte_ids"].table
    measurements = outputs["term_measurements"].table
    weighted = outputs["weighted_ratio"].table
    if byte_ids is None or measurements is None or weighted is None:
        return False
    if len(byte_ids.rows) != sum(len(row) for row in estimate.byte_ids):
        return False
    if len(measurements.rows) != len(estimate.terms) or len(weighted.rows) != 1:
        return False
    cell = weighted.rows[0][0]
    if estimate.weighted_ratio is None:
        return cell.state == "unavailable" and cell.value is None and cell.reason_code == _ZERO_CODE_POINTS
    return cell.state == "finite" and cell.value == estimate.weighted_ratio
