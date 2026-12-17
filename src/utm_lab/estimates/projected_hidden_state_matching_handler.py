"""Thin Mode A handler for projected hidden-state matching."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import PROJECTED_EXPERIMENT_ID
from utm_lab.estimates.projected_hidden_state_matching import (
    ProjectedMatchResult,
    _normalize_active,
    _project,
    _row_sse,
    estimate_projected_hidden_state_matching,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_TOLERANCE = 1e-12
_REQUIRED_OUTPUTS = (
    "active_count",
    "denominator",
    "total_sse",
    "mse",
    "active_indices",
    "projected",
    "normalized_teacher",
    "normalized_student",
    "row_sse",
)


class ProjectedHiddenStateHandler:
    """Project active student rows and check the normalized matching loss."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_projected_hidden_state_matching(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: ProjectedMatchResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "active positions, projected and normalized shapes, finite values, "
        "nonnegative row SSE, the exact denominator, and MSE consistency hold"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != PROJECTED_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the hidden-state matching outputs failed validation",
                    reason=None if complete else "the hidden-state matching outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: ProjectedMatchResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    indices = tuple(index for index, bit in enumerate(estimate.mask) if bit)
    teacher_width = len(estimate.teacher_hidden[0])
    if estimate.active_indices != indices or estimate.active_count != len(indices):
        return False
    if estimate.denominator != estimate.active_count * teacher_width:
        return False
    if not _shapes_hold(estimate, teacher_width):
        return False
    projected = _project(tuple(estimate.student_hidden[index] for index in indices), estimate.projection)
    normalized_teacher = _normalize_active(
        tuple(estimate.teacher_hidden[index] for index in indices),
        estimate.epsilon,
    )
    normalized_student = _normalize_active(projected, estimate.epsilon)
    row_sse = tuple(
        _row_sse(left, right) for left, right in zip(normalized_teacher, normalized_student, strict=True)
    )
    if not _rows_close(estimate.projected, projected):
        return False
    if not _rows_close(estimate.normalized_teacher, normalized_teacher):
        return False
    if not _rows_close(estimate.normalized_student, normalized_student):
        return False
    if len(estimate.row_sse) != len(row_sse):
        return False
    if any(not _close(left, right) for left, right in zip(estimate.row_sse, row_sse, strict=True)):
        return False
    total = math.fsum(estimate.row_sse)
    if not _close(estimate.total_sse, total):
        return False
    if not _close(estimate.mse, estimate.total_sse / estimate.denominator):
        return False
    return _outputs_match(estimate)


def _shapes_hold(estimate: ProjectedMatchResult, teacher_width: int) -> bool:
    matrices = (estimate.projected, estimate.normalized_teacher, estimate.normalized_student)
    if any(len(matrix) != estimate.active_count for matrix in matrices):
        return False
    if any(len(row) != teacher_width for matrix in matrices for row in matrix):
        return False
    if len(estimate.row_sse) != estimate.active_count:
        return False
    values = [value for matrix in matrices for row in matrix for value in row]
    values.extend(estimate.row_sse)
    values.extend((estimate.total_sse, estimate.mse))
    if any(not math.isfinite(value) for value in values):
        return False
    return all(value >= 0.0 for value in (*estimate.row_sse, estimate.total_sse, estimate.mse))


def _rows_close(
    left: tuple[tuple[float, ...], ...],
    right: tuple[tuple[float, ...], ...],
) -> bool:
    if len(left) != len(right):
        return False
    return all(
        len(first) == len(second)
        and all(_close(item, other) for item, other in zip(first, second, strict=True))
        for first, second in zip(left, right, strict=True)
    )


def _outputs_match(estimate: ProjectedMatchResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    if outputs["active_count"].scalar is None or outputs["denominator"].scalar is None:
        return False
    if outputs["total_sse"].scalar is None or outputs["mse"].scalar is None:
        return False
    if outputs["active_count"].scalar.value != estimate.active_count:
        return False
    if outputs["denominator"].scalar.value != estimate.denominator:
        return False
    if not _close(float(outputs["total_sse"].scalar.value or 0.0), estimate.total_sse):
        return False
    if not _close(float(outputs["mse"].scalar.value or 0.0), estimate.mse):
        return False
    positions = _column(outputs["active_indices"], 0)
    if positions != estimate.active_indices:
        return False
    if _pairs(outputs["row_sse"]) != tuple(
        (position, value) for position, value in zip(estimate.active_indices, estimate.row_sse, strict=True)
    ):
        return False
    return (
        _features(outputs["projected"]) == _flat(estimate.active_indices, estimate.projected)
        and _features(outputs["normalized_teacher"]) == _flat(estimate.active_indices, estimate.normalized_teacher)
        and _features(outputs["normalized_student"]) == _flat(estimate.active_indices, estimate.normalized_student)
    )


def _column(output: object, index: int) -> tuple[object, ...]:
    table = output.table  # type: ignore[attr-defined]
    if table is None:
        return ()
    return tuple(row[index].value for row in table.rows)


def _pairs(output: object) -> tuple[tuple[object, object], ...]:
    table = output.table  # type: ignore[attr-defined]
    if table is None:
        return ()
    return tuple((row[0].value, row[1].value) for row in table.rows)


def _features(output: object) -> tuple[tuple[object, object, object], ...]:
    table = output.table  # type: ignore[attr-defined]
    if table is None:
        return ()
    return tuple((row[0].value, row[1].value, row[2].value) for row in table.rows)


def _flat(
    indices: tuple[int, ...],
    matrix: tuple[tuple[float, ...], ...],
) -> tuple[tuple[int, int, float], ...]:
    return tuple(
        (position, feature, float(item))
        for position, row in zip(indices, matrix, strict=True)
        for feature, item in enumerate(row)
    )


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)
