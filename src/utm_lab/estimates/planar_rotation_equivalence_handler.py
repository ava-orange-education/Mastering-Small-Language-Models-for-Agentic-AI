"""Thin Mode A handler for planar rotation equivalence."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import ROTATION_EXPERIMENT_ID
from utm_lab.estimates.planar_rotation_equivalence import (
    PlanarRotation,
    agrees,
    estimate_planar_rotation,
    evaluate_planar_rotation,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "matrix_00",
    "matrix_01",
    "matrix_10",
    "matrix_11",
    "matrix_x",
    "matrix_y",
    "complex_x",
    "complex_y",
    "input_norm",
    "output_norm",
    "recovered_x",
    "recovered_y",
)
_SUMMARY = "the matrix and complex rotations agree and preserve the norm"
_FAIL = "the planar rotation equivalence failed validation"


class PlanarRotationHandler:
    """Rotate one plane vector and check both calculation paths."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_planar_rotation(parameters)
        measured = evaluate_planar_rotation(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: PlanarRotation,
    measured: PlanarRotation,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != ROTATION_EXPERIMENT_ID:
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


def _properties_hold(estimate: PlanarRotation, measured: PlanarRotation) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    return (
        agrees(measured.matrix_x, measured.complex_x)
        and agrees(measured.matrix_y, measured.complex_y)
        and agrees(measured.input_norm, measured.output_norm)
        and agrees(measured.recovered_x, measured.input_x)
        and agrees(measured.recovered_y, measured.input_y)
        and agrees(measured.complex_recovered_x, measured.input_x)
        and agrees(measured.complex_recovered_y, measured.input_y)
    )
