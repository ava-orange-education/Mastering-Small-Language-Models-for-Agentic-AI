"""Scalar affine quantization with ties-to-even rounding.

For each finite value, round x/s to the nearest integer with ties to even,
then add the integer zero-point. Clipping happens after that sum. The
representable interval is s*(qmin-z) through s*(qmax-z). An input outside
that interval can round onto an endpoint without a clipped code.

Flags are exact integers, 1 for true and 0 for false. MSE is the mean of
squared signed reconstruction errors. Arithmetic is IEEE-754 binary64.

C05-M01, pp. 117-118, and Figure 5.2 are the public references.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import AFFINE_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_LENGTH = 8
_MAX_INPUT = 8.0
_MAX_CODE = 16
_MAX_SCALE = 4.0
_MAX_NORMALIZED = 16.0
_MAX_RAW = 32.0
_MAX_RECONSTRUCTION = 16.0
_MAX_SQUARED = 256.0
_MAX_WORK = 24
_MAX_ELEMENTS = 50
_LABEL = "deterministic scalar affine quantization diagnostic"
_DERIVED_KEYS = ("length",)
_RECORDED_ASSUMPTIONS = (
    "Rounding is round-to-nearest, ties to even, and it precedes the integer zero-point.",
    "raw = round(x/s) + z. q = clip(raw, qmin, qmax). x_hat = s*(q-z). error = x_hat - x.",
    "Representable endpoints are x_min = s*(qmin-z) and x_max = s*(qmax-z).",
    "outside_interval, clipped_code, and endpoint_code are independent flags.",
    "An input outside the representable interval can round to an endpoint without clipping.",
    "Flags are exact integers 1 and 0. MSE is the mean of squared signed errors.",
    "Arithmetic is IEEE-754 binary64.",
    (
        "Bounds: 8 values; input magnitude at most 8; code magnitude at most 16; "
        "scale at most 4; |x|/s at most 16; |x|/s + 0.5 + |z| at most 32; "
        "s*(qmax-qmin) at most 16; (that span + max |x|)^2 at most 256; "
        "work is length * (qmax-qmin).bit_length(), at most 24; "
        "serialized elements are 6 * length + int(scale * 4), at most 50."
    ),
)


class AffineQuantizationResult(BaseModel):
    """Codes, reconstruction, signed errors, and independent flags."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    values: tuple[float, ...]
    scale: float
    qmin: StrictInt
    qmax: StrictInt
    zero_point: StrictInt
    x_min: float
    x_max: float
    raw_codes: tuple[int, ...]
    codes: tuple[int, ...]
    reconstructed: tuple[float, ...]
    errors: tuple[float, ...]
    outside: tuple[int, ...]
    clipped: tuple[int, ...]
    endpoint: tuple[int, ...]
    mse: float
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_scalar_affine_quantization(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the request before rounding, clamping, or reconstruction."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if "values" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "values is required")
    values = _values(supplied["values"])
    supplied["values"] = values
    if "scale" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "scale is required")
    scale = _scale(supplied["scale"])
    supplied["scale"] = scale
    for key in ("qmin", "qmax", "zero_point"):
        if key not in supplied:
            raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
        supplied[key] = _code(key, supplied[key])
    qmin = supplied["qmin"]
    qmax = supplied["qmax"]
    zero_point = supplied["zero_point"]
    _range(qmin, qmax, zero_point)
    resolved = _checked(experiment, supplied)
    values = _values(resolved["values"])
    scale = _scale(resolved["scale"])
    qmin = _code("qmin", resolved["qmin"])
    qmax = _code("qmax", resolved["qmax"])
    zero_point = _code("zero_point", resolved["zero_point"])
    _range(qmin, qmax, zero_point)
    _bounds(values, scale, qmin, qmax, zero_point)
    if claimed["length"] is not None and claimed["length"] != len(values):
        raise ContractViolation("INVALID_PARAMETER", "length does not match the supplied values")
    checked = _checked(experiment, {**resolved, "length": len(values)})
    return checked


def estimate_scalar_affine_quantization(
    raw: Mapping[str, Any] | None = None,
) -> AffineQuantizationResult:
    """Validate a vector, then quantize only the admitted elements."""
    experiment = _descriptor()
    resolved = resolve_scalar_affine_quantization(experiment, {} if raw is None else raw)
    return _quantize(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == AFFINE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged affine-quantization descriptor is missing")


def _checked(experiment: ExperimentDescriptor, values: Mapping[str, Any]) -> dict[str, Any]:
    resolved = resolve_parameters(
        experiment.parameter_specs,
        values,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )
    return validate_resolved_parameters(
        experiment.parameter_specs,
        resolved,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )


def _values(value: object) -> tuple[float, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "values rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "values requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "values requires a nonempty list")
    items: list[float] = []
    for item in value:
        if type(item) is not float:
            raise ContractViolation("INVALID_PARAMETER", "values must be floats")
        if not math.isfinite(item):
            raise ContractViolation("INVALID_PARAMETER", "values rejects nonfinite values")
        items.append(0.0 if item == 0.0 else item)
    return tuple(items)


def _scale(value: object) -> float:
    if type(value) is not float:
        raise ContractViolation("INVALID_PARAMETER", "scale requires a float")
    if not math.isfinite(value):
        raise ContractViolation("INVALID_PARAMETER", "scale rejects nonfinite values")
    if value <= 0.0:
        raise ContractViolation("INVALID_PARAMETER", "scale must be positive")
    return value


def _code(name: str, value: object) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    return value


def _range(qmin: int, qmax: int, zero_point: int) -> None:
    if qmin >= qmax:
        raise ContractViolation("INVALID_PARAMETER", "qmin must be less than qmax")
    if zero_point < qmin or zero_point > qmax:
        raise ContractViolation("INVALID_PARAMETER", "zero_point is outside the code range")


def _bounds(
    values: Sequence[float],
    scale: float,
    qmin: int,
    qmax: int,
    zero_point: int,
) -> None:
    if len(values) > _MAX_LENGTH:
        raise ContractViolation("INVALID_PARAMETER", "vector length exceeds the declared bound")
    if any(abs(item) > _MAX_INPUT for item in values):
        raise ContractViolation("INVALID_PARAMETER", "input magnitude exceeds the declared bound")
    if max(abs(qmin), abs(qmax), abs(zero_point)) > _MAX_CODE:
        raise ContractViolation("INVALID_PARAMETER", "code magnitude exceeds the declared bound")
    if scale > _MAX_SCALE:
        raise ContractViolation("INVALID_PARAMETER", "scale exceeds the declared bound")
    normalized = [abs(item) / scale for item in values]
    if any(item > _MAX_NORMALIZED or not math.isfinite(item) for item in normalized):
        raise ContractViolation("INVALID_PARAMETER", "normalized value exceeds the declared bound")
    if any(item + 0.5 + abs(zero_point) > _MAX_RAW for item in normalized):
        raise ContractViolation("INVALID_PARAMETER", "raw-code bound exceeds the declared bound")
    span = qmax - qmin
    reconstruction = scale * span
    if reconstruction > _MAX_RECONSTRUCTION or not math.isfinite(reconstruction):
        raise ContractViolation("INVALID_PARAMETER", "reconstruction exceeds the declared bound")
    peak = max(abs(item) for item in values)
    squared = (reconstruction + peak) ** 2
    if squared > _MAX_SQUARED or not math.isfinite(squared):
        raise ContractViolation("INVALID_PARAMETER", "squared-error bound exceeds the declared bound")
    if len(values) * span.bit_length() > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "quantization work exceeds the declared bound")
    if _elements(len(values), scale) > _MAX_ELEMENTS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized quantization exceeds the declared bound",
        )


def _elements(length: int, scale: float) -> int:
    return 6 * length + int(scale * 4)


def _round_ties_to_even(value: float) -> int:
    return round(value)


def _quantize(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> AffineQuantizationResult:
    values = tuple(resolved["values"])
    scale = resolved["scale"]
    qmin = resolved["qmin"]
    qmax = resolved["qmax"]
    zero_point = resolved["zero_point"]
    x_min = scale * (qmin - zero_point)
    x_max = scale * (qmax - zero_point)
    raw_codes: list[int] = []
    codes: list[int] = []
    reconstructed: list[float] = []
    errors: list[float] = []
    outside: list[int] = []
    clipped: list[int] = []
    endpoint: list[int] = []
    for value in values:
        raw = _round_ties_to_even(value / scale) + zero_point
        code = min(max(raw, qmin), qmax)
        estimate = scale * (code - zero_point)
        raw_codes.append(raw)
        codes.append(code)
        reconstructed.append(estimate)
        errors.append(estimate - value)
        outside.append(1 if value < x_min or value > x_max else 0)
        clipped.append(1 if raw != code else 0)
        endpoint.append(1 if code == qmin or code == qmax else 0)
    mse = math.fsum(error * error for error in errors) / len(errors)
    return AffineQuantizationResult(
        values=values,
        scale=scale,
        qmin=qmin,
        qmax=qmax,
        zero_point=zero_point,
        x_min=x_min,
        x_max=x_max,
        raw_codes=tuple(raw_codes),
        codes=tuple(codes),
        reconstructed=tuple(reconstructed),
        errors=tuple(errors),
        outside=tuple(outside),
        clipped=tuple(clipped),
        endpoint=tuple(endpoint),
        mse=mse,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            raw_codes,
            codes,
            reconstructed,
            errors,
            outside,
            clipped,
            endpoint,
            x_min,
            x_max,
            mse,
        ),
    )


def _outputs(
    raw_codes: Sequence[int],
    codes: Sequence[int],
    reconstructed: Sequence[float],
    errors: Sequence[float],
    outside: Sequence[int],
    clipped: Sequence[int],
    endpoint: Sequence[int],
    x_min: float,
    x_max: float,
    mse: float,
) -> tuple[OutputValue, ...]:
    rows = tuple(
        tuple(
            ScalarValue(state="finite", value=value, unit=None)
            for value in (raw, code, estimate, error, outside_flag, clipped_flag, endpoint_flag)
        )
        for raw, code, estimate, error, outside_flag, clipped_flag, endpoint_flag in zip(
            raw_codes,
            codes,
            reconstructed,
            errors,
            outside,
            clipped,
            endpoint,
            strict=True,
        )
    )
    return (
        _table(
            "quantized",
            (
                "raw_code",
                "code",
                "reconstructed",
                "error",
                "outside_interval",
                "clipped_code",
                "endpoint_code",
            ),
            ("int", "int", "finite_float", "finite_float", "int", "int", "int"),
            rows,
        ),
        _finite("x_min", x_min),
        _finite("x_max", x_max),
        _finite("mse", mse),
        _count("outside_count", sum(outside)),
        _count("clipped_count", sum(clipped)),
        _count("endpoint_count", sum(endpoint)),
        _count("length", len(raw_codes)),
    )


def _finite(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="value"),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
