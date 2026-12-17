"""Thin Mode A handler for vector projection and residual."""

import math
from fractions import Fraction

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import PROJECTION_EXPERIMENT_ID
from utm_lab.estimates.vector_projection_and_residual import (
    COMPARISON_TOLERANCE,
    VectorProjection,
    estimate_vector_projection,
    evaluate_vector_projection,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "dot_product",
    "squared_norm",
    "signed_component",
    "coefficient",
    "projection",
    "residual",
)
_SUMMARY = "the projection, residual, and signed component hold"
_FAIL = "the vector projection and residual failed validation"


class VectorProjectionHandler:
    """Project one vector and keep the exact residual."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_vector_projection(parameters)
        measured = evaluate_vector_projection(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: VectorProjection,
    measured: VectorProjection,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != PROJECTION_EXPERIMENT_ID:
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


def _properties_hold(estimate: VectorProjection, measured: VectorProjection) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured or measured.squared_norm <= 0:
        return False
    dot = sum(left * right for left, right in zip(measured.x, measured.direction, strict=True))
    squared = sum(item * item for item in measured.direction)
    if measured.dot_product != dot or measured.squared_norm != squared:
        return False
    coefficient = Fraction(dot, squared)
    if measured.coefficient != (coefficient.numerator, coefficient.denominator):
        return False
    if not _decomposes(measured, coefficient) or not _orthogonal(measured):
        return False
    expected = dot / math.sqrt(squared)
    return math.isclose(
        measured.signed_component,
        expected,
        rel_tol=COMPARISON_TOLERANCE,
        abs_tol=COMPARISON_TOLERANCE,
    )


def _decomposes(measured: VectorProjection, coefficient: Fraction) -> bool:
    for item, direction, projected, remainder in zip(
        measured.x,
        measured.direction,
        measured.projection,
        measured.residual,
        strict=True,
    ):
        projection = coefficient * direction
        if (projection.numerator, projection.denominator) != projected:
            return False
        if Fraction(item) != projection + Fraction(remainder[0], remainder[1]):
            return False
    return True


def _orthogonal(measured: VectorProjection) -> bool:
    total = Fraction(0)
    for remainder, direction in zip(measured.residual, measured.direction, strict=True):
        total += Fraction(remainder[0], remainder[1]) * direction
    return total == 0
