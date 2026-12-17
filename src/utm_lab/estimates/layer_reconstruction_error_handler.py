"""Thin Mode A handler for layer reconstruction error."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import LAYER_EXPERIMENT_ID
from utm_lab.estimates.layer_reconstruction_error import (
    CandidateError,
    LayerReconstructionResult,
    _direct_squared,
    _trace_squared,
    _weight_mse,
    estimate_layer_reconstruction_error,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_TOLERANCE = 1e-12
_REQUIRED_OUTPUTS = (
    "a_weight_mse",
    "a_calibration_direct",
    "a_calibration_trace",
    "a_calibration_agreement",
    "a_held_out_direct",
    "a_held_out_trace",
    "a_held_out_agreement",
    "b_weight_mse",
    "b_calibration_direct",
    "b_calibration_trace",
    "b_calibration_agreement",
    "b_held_out_direct",
    "b_held_out_trace",
    "b_held_out_agreement",
    "d_in",
    "d_out",
    "n_cal",
    "n_hold",
)


class LayerReconstructionErrorHandler:
    """Compare two candidates and check direct and trace-form errors."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_layer_reconstruction_error(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: LayerReconstructionResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "candidate alignment, nonnegative errors, weight MSE denominator, "
        "separate activation sets, and direct-trace agreement hold"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != LAYER_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the reconstruction outputs failed validation",
                    reason=None if complete else "the reconstruction outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: LayerReconstructionResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.d_in != len(estimate.weights) or estimate.d_out != len(estimate.weights[0]):
        return False
    if estimate.n_cal != len(estimate.calibration) or estimate.n_hold != len(estimate.held_out):
        return False
    pairs = (
        (estimate.candidate_a, estimate.candidate_a_error),
        (estimate.candidate_b, estimate.candidate_b_error),
    )
    for candidate, error in pairs:
        if not _candidate_holds(estimate, candidate, error):
            return False
    return _outputs_match(estimate)


def _candidate_holds(
    estimate: LayerReconstructionResult,
    candidate: tuple[tuple[float, ...], ...],
    error: CandidateError,
) -> bool:
    if len(candidate) != estimate.d_in or any(len(row) != estimate.d_out for row in candidate):
        return False
    difference = tuple(
        tuple(left - right for left, right in zip(row, other, strict=True))
        for row, other in zip(estimate.weights, candidate, strict=True)
    )
    mse = _weight_mse(difference)
    calibration_direct = _direct_squared(estimate.calibration, difference)
    calibration_trace = _trace_squared(estimate.calibration, difference)
    held_direct = _direct_squared(estimate.held_out, difference)
    held_trace = _trace_squared(estimate.held_out, difference)
    values = (
        error.weight_mse,
        error.calibration_direct,
        error.calibration_trace,
        error.held_out_direct,
        error.held_out_trace,
    )
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        return False
    if not _close(error.weight_mse, mse):
        return False
    if len(difference) * len(difference[0]) != estimate.d_in * estimate.d_out:
        return False
    return (
        _close(error.calibration_direct, calibration_direct)
        and _close(error.calibration_trace, calibration_trace)
        and _close(error.held_out_direct, held_direct)
        and _close(error.held_out_trace, held_trace)
        and _close(error.calibration_direct, error.calibration_trace)
        and _close(error.held_out_direct, error.held_out_trace)
        and error.calibration_agreement == 1
        and error.held_out_agreement == 1
    )


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _outputs_match(estimate: LayerReconstructionResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    expected: dict[str, int | float] = {
        "d_in": estimate.d_in,
        "d_out": estimate.d_out,
        "n_cal": estimate.n_cal,
        "n_hold": estimate.n_hold,
    }
    for prefix, error in (
        ("a", estimate.candidate_a_error),
        ("b", estimate.candidate_b_error),
    ):
        expected[f"{prefix}_weight_mse"] = error.weight_mse
        expected[f"{prefix}_calibration_direct"] = error.calibration_direct
        expected[f"{prefix}_calibration_trace"] = error.calibration_trace
        expected[f"{prefix}_calibration_agreement"] = error.calibration_agreement
        expected[f"{prefix}_held_out_direct"] = error.held_out_direct
        expected[f"{prefix}_held_out_trace"] = error.held_out_trace
        expected[f"{prefix}_held_out_agreement"] = error.held_out_agreement
    for output_id, value in expected.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.state != "finite" or scalar.value != value:
            return False
    return True
