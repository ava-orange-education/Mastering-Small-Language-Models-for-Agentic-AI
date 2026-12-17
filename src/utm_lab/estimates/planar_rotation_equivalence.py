"""Show that a real rotation matrix matches multiplication by exp(i*theta).

AA-M12 through AA-M14, pp. 455-461, and solved exercise 7, pp. 463-464,
are the public references. The numeric bounds, degree input, and tolerances
are supplementary.
"""

import cmath
import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import ROTATION_EXPERIMENT_ID

COMPARISON_TOLERANCE = 1e-12
_VECTOR = "vector"
_ANGLE = "angle_deg"
_COUNT = "coordinate_count"
_MIN = -100.0
_MAX = 100.0
_ANGLE_MIN = -360
_ANGLE_MAX = 360


class PlanarRotation(BaseModel):
    """Matrix and complex images of one counterclockwise plane rotation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    angle_deg: StrictInt
    input_x: StrictFloat
    input_y: StrictFloat
    matrix_00: StrictFloat
    matrix_01: StrictFloat
    matrix_10: StrictFloat
    matrix_11: StrictFloat
    matrix_x: StrictFloat
    matrix_y: StrictFloat
    complex_x: StrictFloat
    complex_y: StrictFloat
    input_norm: StrictFloat
    output_norm: StrictFloat
    recovered_x: StrictFloat
    recovered_y: StrictFloat
    complex_recovered_x: StrictFloat
    complex_recovered_y: StrictFloat
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_planar_rotation(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the vector and signed angle before a lease."""
    unknown = set(supplied) - {_VECTOR, _ANGLE, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    vector = _vector(supplied.get(_VECTOR, _MISSING))
    angle = _angle(supplied.get(_ANGLE, _MISSING))
    _declared_count(supplied, _COUNT, len(vector))
    return _checked(
        experiment,
        {_VECTOR: list(vector), _ANGLE: angle, _COUNT: len(vector)},
    )


def estimate_planar_rotation(raw: Mapping[str, Any] | None = None) -> PlanarRotation:
    """Resolve one plane vector, then rotate it."""
    experiment = _descriptor()
    resolved = resolve_planar_rotation(experiment, {} if raw is None else raw)
    return evaluate_planar_rotation(resolved)


def evaluate_planar_rotation(resolved: Mapping[str, Any]) -> PlanarRotation:
    """Rotate a pair that has already passed validation."""
    raw_x, raw_y = resolved[_VECTOR]
    angle = int(resolved[_ANGLE])
    x = float(raw_x)
    y = float(raw_y)
    theta = angle * math.pi / 180.0
    cosine = math.cos(theta)
    sine = math.sin(theta)
    matrix_x = cosine * x - sine * y
    matrix_y = sine * x + cosine * y
    product = complex(x, y) * cmath.exp(1j * theta)
    inverse = theta * -1.0
    inverse_cosine = math.cos(inverse)
    inverse_sine = math.sin(inverse)
    recovered_x = inverse_cosine * matrix_x - inverse_sine * matrix_y
    recovered_y = inverse_sine * matrix_x + inverse_cosine * matrix_y
    restored = complex(product.real, product.imag) * cmath.exp(1j * inverse)
    input_norm = math.hypot(x, y)
    output_norm = math.hypot(matrix_x, matrix_y)
    evidence = rotation_evidence(
        angle,
        raw_x,
        raw_y,
        cosine,
        -sine,
        sine,
        cosine,
        matrix_x,
        matrix_y,
        product.real,
        product.imag,
        input_norm,
        output_norm,
        recovered_x,
        recovered_y,
    )
    return PlanarRotation(
        angle_deg=angle,
        input_x=x,
        input_y=y,
        matrix_00=cosine,
        matrix_01=-sine,
        matrix_10=sine,
        matrix_11=cosine,
        matrix_x=matrix_x,
        matrix_y=matrix_y,
        complex_x=product.real,
        complex_y=product.imag,
        input_norm=input_norm,
        output_norm=output_norm,
        recovered_x=recovered_x,
        recovered_y=recovered_y,
        complex_recovered_x=restored.real,
        complex_recovered_y=restored.imag,
        evidence=evidence,
        outputs=_outputs(
            cosine,
            -sine,
            sine,
            cosine,
            matrix_x,
            matrix_y,
            product.real,
            product.imag,
            input_norm,
            output_norm,
            recovered_x,
            recovered_y,
        ),
    )


def rotation_evidence(
    angle: int,
    raw_x: Any,
    raw_y: Any,
    matrix_00: float,
    matrix_01: float,
    matrix_10: float,
    matrix_11: float,
    matrix_x: float,
    matrix_y: float,
    complex_x: float,
    complex_y: float,
    input_norm: float,
    output_norm: float,
    recovered_x: float,
    recovered_y: float,
) -> str:
    """Join the signed angle, input vector, and both rotated pairs."""
    return (
        f"{angle}|{raw_x}|{raw_y}|{matrix_00}|{matrix_01}|{matrix_10}|{matrix_11}|"
        f"{matrix_x}|{matrix_y}|{complex_x}|{complex_y}|{input_norm}|{output_norm}|"
        f"{recovered_x}|{recovered_y}"
    )


def agrees(left: float, right: float) -> bool:
    """Compare two reals with absolute and relative tolerance 1e-12."""
    return math.isclose(left, right, rel_tol=COMPARISON_TOLERANCE, abs_tol=COMPARISON_TOLERANCE)


class _Missing:
    pass


_MISSING = _Missing()


def _vector(value: Any) -> tuple[Any, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "vector is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "vector rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "vector requires a list")
    if len(value) != 2:
        raise ContractViolation("INVALID_PARAMETER", "vector requires exactly two coordinates")
    return (_coordinate(value[0]), _coordinate(value[1]))


def _coordinate(value: Any) -> Any:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "vector rejects explicit null")
    if type(value) is bool or type(value) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", "vector requires a finite real")
    if type(value) is float and not math.isfinite(value):
        raise ContractViolation("INVALID_PARAMETER", "vector rejects a non-finite number")
    if value < _MIN or value > _MAX:
        raise ContractViolation("INVALID_PARAMETER", "vector is outside the numeric domain")
    return value


def _angle(value: Any) -> int:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "angle_deg is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "angle_deg rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "angle_deg requires an int")
    if value < _ANGLE_MIN or value > _ANGLE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "angle_deg is outside the degree domain")
    return value


def _declared_count(supplied: Mapping[str, Any], key: str, count: int) -> None:
    if key not in supplied:
        return
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", f"{key} does not match the supplied rows")


def _finite(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="1"),
    )


def _outputs(
    matrix_00: float,
    matrix_01: float,
    matrix_10: float,
    matrix_11: float,
    matrix_x: float,
    matrix_y: float,
    complex_x: float,
    complex_y: float,
    input_norm: float,
    output_norm: float,
    recovered_x: float,
    recovered_y: float,
) -> tuple[OutputValue, ...]:
    values = (
        ("matrix_00", matrix_00),
        ("matrix_01", matrix_01),
        ("matrix_10", matrix_10),
        ("matrix_11", matrix_11),
        ("matrix_x", matrix_x),
        ("matrix_y", matrix_y),
        ("complex_x", complex_x),
        ("complex_y", complex_y),
        ("input_norm", input_norm),
        ("output_norm", output_norm),
        ("recovered_x", recovered_x),
        ("recovered_y", recovered_y),
    )
    return tuple(_finite(output_id, value) for output_id, value in values)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == ROTATION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged planar rotation descriptor is missing")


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
