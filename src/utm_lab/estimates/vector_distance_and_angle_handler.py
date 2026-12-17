"""Thin Mode A handler for vector distance and angle."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import VECTOR_EXPERIMENT_ID
from utm_lab.estimates.vector_distance_and_angle import (
    COMPARISON_TOLERANCE,
    VectorDistance,
    estimate_vector_distance,
    evaluate_vector_distance,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "dot_product",
    "norm_u_squared",
    "norm_v_squared",
    "distance_squared",
    "norm_u",
    "norm_v",
    "distance",
    "cosine",
    "cosine_dissimilarity",
    "angle_radians",
)
_SUMMARY = "the exact products and finite norm, distance, and angle hold"
_FAIL = "the vector distance and angle failed validation"


class VectorDistanceHandler:
    """Score one immutable vector pair and check its geometry."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_vector_distance(parameters)
        measured = evaluate_vector_distance(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: VectorDistance,
    measured: VectorDistance,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != VECTOR_EXPERIMENT_ID:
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


def _properties_hold(estimate: VectorDistance, measured: VectorDistance) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    squared = abs(measured.distance * measured.distance - measured.distance_squared)
    if squared > COMPARISON_TOLERANCE:
        return False
    if measured.cosine is None:
        return measured.cosine_dissimilarity is None and measured.angle_radians is None
    reconstructed = abs(measured.cosine * measured.norm_u * measured.norm_v - measured.dot_product)
    dissimilarity = abs(measured.cosine_dissimilarity - (1.0 - measured.cosine))
    angle = abs(measured.angle_radians - math.acos(measured.cosine))
    return (
        reconstructed <= COMPARISON_TOLERANCE
        and dissimilarity <= COMPARISON_TOLERANCE
        and angle <= COMPARISON_TOLERANCE
    )
