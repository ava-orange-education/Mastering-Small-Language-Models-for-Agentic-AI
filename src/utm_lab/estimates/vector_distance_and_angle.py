"""Compute the L2 norm, Euclidean distance, and cosine angle of two vectors.

AA-M09 and AA-M10, Appendix A sections 3-4, pp. 452-455, are the public
references. The integer bounds, zero-vector representation, and numerical
tolerances are supplementary.
"""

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
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import VECTOR_EXPERIMENT_ID

COMPARISON_TOLERANCE = 1e-12
_U = "u"
_V = "v"
_DIMENSION = "dimension"
_DIM_MAX = 8
_INT_MIN = -100
_INT_MAX = 100
_ZERO = "zero_vector"


class VectorDistance(BaseModel):
    """Exact integer products and the finite norm, distance, and angle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    u: tuple[StrictInt, ...]
    v: tuple[StrictInt, ...]
    dot_product: StrictInt
    norm_u_squared: StrictInt
    norm_v_squared: StrictInt
    distance_squared: StrictInt
    norm_u: StrictFloat
    norm_v: StrictFloat
    distance: StrictFloat
    cosine: StrictFloat | None
    cosine_dissimilarity: StrictFloat | None
    angle_radians: StrictFloat | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_vector_distance(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate both vectors completely before a lease."""
    unknown = set(supplied) - {_U, _V, _DIMENSION}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    u = _coordinates(supplied.get(_U, _MISSING), _U)
    v = _coordinates(supplied.get(_V, _MISSING), _V)
    if len(u) != len(v):
        raise ContractViolation("INVALID_PARAMETER", "vector lengths do not match")
    _declared_count(supplied, _DIMENSION, len(u))
    return _checked(
        experiment,
        {_U: list(u), _V: list(v), _DIMENSION: len(u)},
    )


def estimate_vector_distance(raw: Mapping[str, Any] | None = None) -> VectorDistance:
    """Resolve one vector pair, then score it."""
    experiment = _descriptor()
    resolved = resolve_vector_distance(experiment, {} if raw is None else raw)
    return evaluate_vector_distance(resolved)


def evaluate_vector_distance(resolved: Mapping[str, Any]) -> VectorDistance:
    """Score a pair that has already passed validation."""
    u = tuple(int(item) for item in resolved[_U])
    v = tuple(int(item) for item in resolved[_V])
    dot = sum(left * right for left, right in zip(u, v, strict=True))
    norm_u_squared = sum(item * item for item in u)
    norm_v_squared = sum(item * item for item in v)
    distance_squared = sum((left - right) ** 2 for left, right in zip(u, v, strict=True))
    norm_u = math.sqrt(norm_u_squared)
    norm_v = math.sqrt(norm_v_squared)
    distance = math.sqrt(distance_squared)
    if norm_u == 0.0 or norm_v == 0.0:
        cosine = None
        dissimilarity = None
        angle = None
    else:
        cosine = _clamp(dot / (norm_u * norm_v))
        dissimilarity = 1.0 - cosine
        angle = math.acos(cosine)
    evidence = vector_evidence(
        dot,
        norm_u_squared,
        norm_v_squared,
        distance_squared,
        norm_u,
        norm_v,
        distance,
        cosine,
        dissimilarity,
        angle,
    )
    return VectorDistance(
        u=u,
        v=v,
        dot_product=dot,
        norm_u_squared=norm_u_squared,
        norm_v_squared=norm_v_squared,
        distance_squared=distance_squared,
        norm_u=norm_u,
        norm_v=norm_v,
        distance=distance,
        cosine=cosine,
        cosine_dissimilarity=dissimilarity,
        angle_radians=angle,
        evidence=evidence,
        outputs=_outputs(
            dot,
            norm_u_squared,
            norm_v_squared,
            distance_squared,
            norm_u,
            norm_v,
            distance,
            cosine,
            dissimilarity,
            angle,
        ),
    )


def vector_evidence(
    dot: int,
    norm_u_squared: int,
    norm_v_squared: int,
    distance_squared: int,
    norm_u: float,
    norm_v: float,
    distance: float,
    cosine: float | None,
    dissimilarity: float | None,
    angle: float | None,
) -> str:
    """Join the exact products and the finite or unavailable angle terms."""
    return (
        f"{dot}|{norm_u_squared}|{norm_v_squared}|{distance_squared}|"
        f"{norm_u}|{norm_v}|{distance}|{_shown(cosine)}|{_shown(dissimilarity)}|{_shown(angle)}"
    )


def _clamp(value: float) -> float:
    if value > 1.0:
        return 1.0
    if value < -1.0:
        return -1.0
    return value


def _shown(value: float | None) -> str:
    return _ZERO if value is None else str(value)


class _Missing:
    pass


_MISSING = _Missing()


def _coordinates(value: Any, name: str) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires 1 to 8 coordinates")
    if len(value) > _DIM_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} exceeds its bound")
    return tuple(_coordinate(item, name) for item in value)


def _coordinate(value: Any, name: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if value < _INT_MIN or value > _INT_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the integer domain")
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


def _exact(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="1"),
    )


def _finite(output_id: str, value: float, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _angle_term(output_id: str, value: float | None, unit: str) -> OutputValue:
    if value is None:
        cell = ScalarValue(state="unavailable", reason_code=_ZERO, unit=unit)
    else:
        cell = ScalarValue(state="finite", value=value, unit=unit)
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit=unit),),
            rows=((cell,),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _outputs(
    dot: int,
    norm_u_squared: int,
    norm_v_squared: int,
    distance_squared: int,
    norm_u: float,
    norm_v: float,
    distance: float,
    cosine: float | None,
    dissimilarity: float | None,
    angle: float | None,
) -> tuple[OutputValue, ...]:
    return (
        _exact("dot_product", dot),
        _exact("norm_u_squared", norm_u_squared),
        _exact("norm_v_squared", norm_v_squared),
        _exact("distance_squared", distance_squared),
        _finite("norm_u", norm_u, "1"),
        _finite("norm_v", norm_v, "1"),
        _finite("distance", distance, "1"),
        _angle_term("cosine", cosine, "1"),
        _angle_term("cosine_dissimilarity", dissimilarity, "1"),
        _angle_term("angle_radians", angle, "rad"),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == VECTOR_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged vector distance descriptor is missing")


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
