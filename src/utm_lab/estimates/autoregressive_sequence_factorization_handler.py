"""Thin Mode A handler for autoregressive sequence factorization."""

import math
from fractions import Fraction

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.units import FACTORIZATION_EXPERIMENT_ID
from utm_lab.estimates.autoregressive_sequence_factorization import (
    SequenceFactorization,
    estimate_sequence_factorization,
    evaluate_sequence_factorization,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "factors",
    "prefixes",
    "full_probability",
    "full_log_probability",
    "scored_probability",
    "scored_count",
    "total_nll",
    "mean_nll",
)
_UNIT = 10_000
_TOLERANCE = 1e-12
_SUMMARY = "the sequence factorization and scored factors hold"
_FAIL = "the autoregressive sequence factorization failed validation"


class AutoregressiveFactorizationHandler:
    """Factor a fixed sequence and keep scored factors separate."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_sequence_factorization(parameters)
        measured = evaluate_sequence_factorization(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: SequenceFactorization,
    measured: SequenceFactorization,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != FACTORIZATION_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else _FAIL,
                    evidence_reference=estimate.evidence if complete else None,
                    reason=None if complete else _FAIL,
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: SequenceFactorization, measured: SequenceFactorization) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    identifiers = measured.vocabulary_ids
    observed = measured.observed_ids
    matrix = measured.conditional_masses_bps
    mask = measured.score_mask
    columns = {identifier: index for index, identifier in enumerate(identifiers)}
    selected = tuple(matrix[index][columns[target]] for index, target in enumerate(observed))
    if measured.selected_masses_bps != selected:
        return False
    full = _product(selected)
    scored_masses = tuple(mass for mass, flag in zip(selected, mask, strict=True) if flag)
    if measured.full_probability != full or measured.scored_probability != _product(scored_masses):
        return False
    if measured.scored_count != len(scored_masses):
        return False
    if not _logs_hold(measured, selected, mask):
        return False
    outputs = {item.output_id: item for item in measured.outputs}
    return _tables_hold(outputs, observed, selected, mask, measured)


def _product(masses: tuple[int, ...]) -> tuple[int, int]:
    value = Fraction(1)
    for mass in masses:
        value *= Fraction(mass, _UNIT)
    return (value.numerator, value.denominator)


def _logs_hold(
    measured: SequenceFactorization,
    selected: tuple[int, ...],
    mask: tuple[bool, ...],
) -> bool:
    zeros = tuple(index for index, mass in enumerate(selected) if mass == 0)
    scored_zeros = tuple(
        index for index, (mass, flag) in enumerate(zip(selected, mask, strict=True)) if flag and mass == 0
    )
    if zeros:
        if measured.full_log_probability is not None or measured.full_log_reason != _joined("zero_factor", zeros):
            return False
    else:
        expected = math.log(measured.full_probability[0]) - math.log(measured.full_probability[1])
        if measured.full_log_reason is not None or not _close(measured.full_log_probability, expected):
            return False
        if not _close(_sum_logs(selected), expected):
            return False
    if measured.scored_count == 0:
        return (
            measured.total_nll == 0.0
            and measured.total_nll_reason is None
            and measured.mean_nll is None
            and measured.mean_nll_reason == "empty_score"
        )
    if scored_zeros:
        reason = _joined("zero_scored_factor", scored_zeros)
        return (
            measured.total_nll is None
            and measured.mean_nll is None
            and measured.total_nll_reason == reason
            and measured.mean_nll_reason == reason
        )
    total = -(math.log(measured.scored_probability[0]) - math.log(measured.scored_probability[1]))
    if measured.total_nll_reason is not None or measured.mean_nll_reason is not None:
        return False
    if not _close(measured.total_nll, total) or not _close(measured.mean_nll, total / measured.scored_count):
        return False
    scored = tuple(mass for mass, flag in zip(selected, mask, strict=True) if flag)
    return _close(measured.total_nll, -_sum_logs(scored))


def _sum_logs(masses: tuple[int, ...]) -> float:
    return math.fsum(math.log(mass) - math.log(_UNIT) for mass in masses)


def _joined(kind: str, positions: tuple[int, ...]) -> str:
    return f"{kind}:{','.join(str(item) for item in positions)}"


def _close(left: float | None, right: float) -> bool:
    if left is None or not math.isfinite(left):
        return False
    return math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _tables_hold(
    outputs: dict[str, OutputValue],
    observed: tuple[int, ...],
    selected: tuple[int, ...],
    mask: tuple[bool, ...],
    measured: SequenceFactorization,
) -> bool:
    factors = outputs["factors"].table
    prefixes = outputs["prefixes"].table
    full = outputs["full_probability"].table
    full_log = outputs["full_log_probability"].table
    scored = outputs["scored_probability"].table
    count = outputs["scored_count"].scalar
    total = outputs["total_nll"].table
    mean = outputs["mean_nll"].table
    if any(item is None for item in (factors, prefixes, full, full_log, scored, count, total, mean)):
        return False
    if count.value != measured.scored_count:
        return False
    if not _ratio_row(full, measured.full_probability) or not _ratio_row(scored, measured.scored_probability):
        return False
    if not _tagged_row(full_log, measured.full_log_probability, measured.full_log_reason):
        return False
    if not _tagged_row(total, measured.total_nll, measured.total_nll_reason):
        return False
    if not _tagged_row(mean, measured.mean_nll, measured.mean_nll_reason):
        return False
    for index, (target, mass, flag) in enumerate(zip(observed, selected, mask, strict=True)):
        row = factors.rows[index]
        if tuple(cell.value for cell in row[:4]) != (index, target, mass, int(flag)):
            return False
        if not _factor_log(row[4], index, mass):
            return False
    expected_prefix = tuple(
        (position, offset, token)
        for position in range(len(observed))
        for offset, token in enumerate(observed[:position])
    )
    shown = tuple(tuple(cell.value for cell in row) for row in prefixes.rows)
    return shown == expected_prefix and len(factors.rows) == len(observed)


def _ratio_row(table: object, ratio: tuple[int, int]) -> bool:
    rows = table.rows  # type: ignore[attr-defined]
    return len(rows) == 1 and tuple(cell.value for cell in rows[0]) == ratio


def _tagged_row(table: object, value: float | None, reason: str | None) -> bool:
    cell = table.rows[0][0]  # type: ignore[attr-defined]
    if reason is None:
        return cell.state == "finite" and cell.value == value and cell.reason_code is None
    if reason == "empty_score":
        return cell.state == "unavailable" and cell.value is None and cell.reason_code == reason
    state = "negative_infinity" if reason.startswith("zero_factor:") else "positive_infinity"
    return cell.state == state and cell.value is None and cell.reason_code == reason


def _factor_log(cell: object, index: int, mass: int) -> bool:
    if mass == 0:
        return (
            cell.state == "negative_infinity"  # type: ignore[attr-defined]
            and cell.value is None  # type: ignore[attr-defined]
            and cell.reason_code == f"zero_factor:{index}"  # type: ignore[attr-defined]
        )
    expected = math.log(mass) - math.log(_UNIT)
    return (
        cell.state == "finite"  # type: ignore[attr-defined]
        and cell.reason_code is None  # type: ignore[attr-defined]
        and _close(cell.value, expected)  # type: ignore[attr-defined]
    )
