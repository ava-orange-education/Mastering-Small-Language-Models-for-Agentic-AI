"""Project one integer vector onto a nonzero integer direction.

AB-M07 and AB-M08, Appendix B section 4, pp. 479-482, give the dot
product, signed scalar component, and vector projection. The finite
input bounds, rational evidence, and residual checks are supplementary.
"""

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import PROJECTION_EXPERIMENT_ID

COMPARISON_TOLERANCE = 1e-12
_X = "x"
_DIRECTION = "direction"
_DIMENSION = "dimension"
_LENGTH_MAX = 8
_INT_MIN = -100
_INT_MAX = 100
_KNOWN = {_X, _DIRECTION, _DIMENSION}
_Ratio = tuple[int, int]


class VectorProjection(BaseModel):
    """Exact projection, residual, and finite signed component."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: tuple[StrictInt, ...]
    direction: tuple[StrictInt, ...]
    dot_product: StrictInt
    squared_norm: StrictInt
    signed_component: StrictFloat
    coefficient: tuple[StrictInt, StrictInt]
    projection: tuple[tuple[StrictInt, StrictInt], ...]
    residual: tuple[tuple[StrictInt, StrictInt], ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_vector_projection(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate both vectors before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    x = _vector(supplied.get(_X, _MISSING), _X)
    direction = _vector(supplied.get(_DIRECTION, _MISSING), _DIRECTION)
    if len(x) != len(direction):
        raise ContractViolation("INVALID_PARAMETER", "x and direction have different lengths")
    if sum(item * item for item in direction) == 0:
        raise ContractViolation("INVALID_PARAMETER", "direction rejects a zero vector")
    _declared(supplied, len(x))
    return _checked(
        experiment,
        {_X: list(x), _DIRECTION: list(direction), _DIMENSION: len(x)},
    )


def estimate_vector_projection(raw: Mapping[str, Any] | None = None) -> VectorProjection:
    """Resolve one pair, then project it."""
    experiment = _descriptor()
    resolved = resolve_vector_projection(experiment, {} if raw is None else raw)
    return evaluate_vector_projection(resolved)


def evaluate_vector_projection(resolved: Mapping[str, Any]) -> VectorProjection:
    """Project a pair that has already passed validation."""
    x = tuple(int(item) for item in resolved[_X])
    direction = tuple(int(item) for item in resolved[_DIRECTION])
    dot = sum(left * right for left, right in zip(x, direction, strict=True))
    squared = sum(item * item for item in direction)
    coefficient = Fraction(dot, squared)
    projection = tuple(_ratio(coefficient * item) for item in direction)
    residual = tuple(_ratio(Fraction(item) - Fraction(num, den)) for item, (num, den) in zip(x, projection, strict=True))
    component = dot / math.sqrt(squared)
    evidence = projection_evidence(dot, squared, coefficient, component, projection, residual)
    return VectorProjection(
        x=x,
        direction=direction,
        dot_product=dot,
        squared_norm=squared,
        signed_component=component,
        coefficient=_ratio(coefficient),
        projection=projection,
        residual=residual,
        evidence=evidence,
        outputs=_outputs(dot, squared, component, coefficient, projection, residual),
    )


def projection_evidence(
    dot: int,
    squared: int,
    coefficient: Fraction,
    component: float,
    projection: tuple[_Ratio, ...],
    residual: tuple[_Ratio, ...],
) -> str:
    """Join the exact products, the signed component, and both vectors."""
    return (
        f"{dot}|{squared}|{coefficient.numerator}/{coefficient.denominator}|{component}|"
        f"{_shown(projection)}|{_shown(residual)}"
    )


def _ratio(value: Fraction) -> _Ratio:
    return (value.numerator, value.denominator)


def _shown(vector: tuple[_Ratio, ...]) -> str:
    return ",".join(f"{numerator}/{denominator}" for numerator, denominator in vector)


class _Missing:
    pass


_MISSING = _Missing()


def _vector(value: Any, key: str) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects an empty vector")
    if len(value) > _LENGTH_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds its bound")
    return tuple(_integer(item, key) for item in value)


def _integer(value: Any, key: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < _INT_MIN or value > _INT_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the integer domain")
    return value


def _declared(supplied: Mapping[str, Any], count: int) -> None:
    if _DIMENSION not in supplied:
        return
    value = supplied[_DIMENSION]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "dimension rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "dimension requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", "dimension does not match the vector length")


def _exact(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="1"),
    )


def _component(value: float) -> OutputValue:
    return OutputValue(
        output_id="signed_component",
        scalar=ScalarValue(state="finite", value=value, unit="1"),
    )


def _coefficient(value: Fraction) -> OutputValue:
    columns = (
        ColumnSpec(column_id="numerator", value_type="int", unit="1"),
        ColumnSpec(column_id="denominator", value_type="int", unit="1"),
    )
    row = (
        ScalarValue(state="finite", value=value.numerator, unit="1"),
        ScalarValue(state="finite", value=value.denominator, unit="1"),
    )
    return OutputValue(
        output_id="coefficient",
        table=TablePayload(
            column_ids=("numerator", "denominator"),
            columns=columns,
            rows=(row,),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _pairs(output_id: str, vector: tuple[_Ratio, ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="coordinate", value_type="int", unit="1"),
        ColumnSpec(column_id="numerator", value_type="int", unit="1"),
        ColumnSpec(column_id="denominator", value_type="int", unit="1"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="1"),
            ScalarValue(state="finite", value=numerator, unit="1"),
            ScalarValue(state="finite", value=denominator, unit="1"),
        )
        for index, (numerator, denominator) in enumerate(vector)
    )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=("coordinate", "numerator", "denominator"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_LENGTH_MAX,
        ),
    )


def _outputs(
    dot: int,
    squared: int,
    component: float,
    coefficient: Fraction,
    projection: tuple[_Ratio, ...],
    residual: tuple[_Ratio, ...],
) -> tuple[OutputValue, ...]:
    return (
        _exact("dot_product", dot),
        _exact("squared_norm", squared),
        _component(component),
        _coefficient(coefficient),
        _pairs("projection", projection),
        _pairs("residual", residual),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == PROJECTION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged vector projection descriptor is missing")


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
