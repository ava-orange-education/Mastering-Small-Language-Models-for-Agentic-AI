"""Thin Mode A handler for scalar affine quantization."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import AFFINE_EXPERIMENT_ID
from utm_lab.estimates.scalar_affine_quantization import (
    AffineQuantizationResult,
    _round_ties_to_even,
    estimate_scalar_affine_quantization,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "quantized",
    "x_min",
    "x_max",
    "mse",
    "outside_count",
    "clipped_count",
    "endpoint_count",
    "length",
)
_TOLERANCE = 1e-12


class ScalarAffineQuantizationHandler:
    """Quantize one admitted vector and check codes, errors, and flags."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_scalar_affine_quantization(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: AffineQuantizationResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "alignment, code bounds, reconstruction, signed errors, finite nonnegative MSE, "
        "and independent flag counts agree"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != AFFINE_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the quantization outputs failed validation",
                    reason=None if complete else "the quantization outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: AffineQuantizationResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    count = len(estimate.values)
    rows = (
        estimate.raw_codes,
        estimate.codes,
        estimate.reconstructed,
        estimate.errors,
        estimate.outside,
        estimate.clipped,
        estimate.endpoint,
    )
    if count == 0 or any(len(row) != count for row in rows):
        return False
    if estimate.qmin >= estimate.qmax:
        return False
    if estimate.zero_point < estimate.qmin or estimate.zero_point > estimate.qmax:
        return False
    if not math.isfinite(estimate.mse) or estimate.mse < 0.0:
        return False
    for value, raw, code, reconstructed, error, outside, clipped, endpoint in zip(
        estimate.values,
        *rows,
        strict=True,
    ):
        if type(raw) is not int or type(code) is not int:
            return False
        if code < estimate.qmin or code > estimate.qmax:
            return False
        expected_raw = _round_ties_to_even(value / estimate.scale) + estimate.zero_point
        if raw != expected_raw:
            return False
        expected_estimate = estimate.scale * (code - estimate.zero_point)
        if not _close(reconstructed, expected_estimate) or not _close(error, reconstructed - value):
            return False
        expected_outside = 1 if value < estimate.x_min or value > estimate.x_max else 0
        expected_clipped = 1 if raw != code else 0
        expected_endpoint = 1 if code in {estimate.qmin, estimate.qmax} else 0
        if (outside, clipped, endpoint) != (expected_outside, expected_clipped, expected_endpoint):
            return False
    mean = math.fsum(error * error for error in estimate.errors) / count
    if not _close(estimate.mse, mean):
        return False
    if estimate.outside.count(1) + estimate.outside.count(0) != count:
        return False
    counts = (
        sum(estimate.outside),
        sum(estimate.clipped),
        sum(estimate.endpoint),
    )
    return _outputs_match(estimate, counts)


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _outputs_match(estimate: AffineQuantizationResult, counts: tuple[int, int, int]) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    table = outputs["quantized"].table
    if table is None or len(table.rows) != len(estimate.values):
        return False
    expected_rows = list(
        zip(
            estimate.raw_codes,
            estimate.codes,
            estimate.reconstructed,
            estimate.errors,
            estimate.outside,
            estimate.clipped,
            estimate.endpoint,
            strict=True,
        )
    )
    if [tuple(cell.value for cell in row) for row in table.rows] != expected_rows:
        return False
    scalars = {
        "x_min": estimate.x_min,
        "x_max": estimate.x_max,
        "mse": estimate.mse,
        "outside_count": counts[0],
        "clipped_count": counts[1],
        "endpoint_count": counts[2],
        "length": len(estimate.values),
    }
    for output_id, expected in scalars.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.state != "finite" or scalar.value != expected:
            return False
    return True
