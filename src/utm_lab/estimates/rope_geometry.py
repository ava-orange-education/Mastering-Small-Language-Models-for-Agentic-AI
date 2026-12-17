"""Deterministic RoPE geometry and the relative-position score identity.

Adjacent coordinates form pairs (2r, 2r+1). The frequency base is fixed at
10,000. The signed offset is q-p, and a negative offset is rotated directly.
Arithmetic is IEEE-754 binary64. Limits are enforced before any rotation.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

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
from utm_lab.contracts.units import ROPE_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_ROPE_BASE = 10_000.0
_MAX_WIDTH = 16
_MAX_POSITION = 4_096
_MAX_ABS_ELEMENT = 1_000_000.0
_MAX_WORK = 44
_MAX_OUTPUT_ELEMENTS = 23
_SERIALIZED_CELL_BYTES = 400
_SERIALIZED_OVERHEAD_BYTES = 8_192
_MAX_SERIALIZED_BYTES = 17_392
_LABEL = "deterministic RoPE relative-position scores"
_DERIVED_KEYS = ("vector_width",)
_RECORDED_ASSUMPTIONS = (
    "Adjacent coordinates are paired as (2r, 2r+1). The frequency base is fixed at 10000.",
    "The signed offset is q-p. A negative offset is rotated directly when q < p.",
    "absolute_position_score = dot(R(p)u, R(q)v) and relative_position_score = dot(u, R(q-p)v). Both are deterministic unscaled dot products.",
    "Common-shift invariance holds for fixed vector content and a fixed frequency schedule.",
    "Arithmetic is IEEE-754 binary64. Approximate comparisons use relative tolerance 1e-12 and absolute tolerance 1e-12.",
    (
        "Bounds: even width at most 16; absolute positions at most 4096; absolute vector entries "
        "at most 1000000; work at most 44; output elements at most 23; serialized estimate at "
        "most 17392 bytes. Work counts both absolute rotations, the relative rotation, both "
        "dot products, and the frequencies."
    ),
)


class RopeGeometryResult(BaseModel):
    """Rotated vectors, frequencies, signed offset, and both unscaled scores."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rotated_query: tuple[float, ...]
    rotated_key: tuple[float, ...]
    frequencies: tuple[float, ...]
    position_offset: StrictInt
    absolute_position_score: float
    relative_position_score: float
    vector_width: StrictInt
    query_position: StrictInt
    key_position: StrictInt
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_rope_geometry(experiment: ExperimentDescriptor, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve one RoPE request before rotating either vector."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    resolved = _checked(experiment, supplied)
    query, key = _vector(resolved["u"], "u"), _vector(resolved["v"], "v")
    query_position = _position(resolved["query_position"], "query_position")
    key_position = _position(resolved["key_position"], "key_position")
    width = _width(query, key)
    if claimed["vector_width"] is not None and claimed["vector_width"] != width:
        raise ContractViolation("INVALID_PARAMETER", "vector_width does not match the supplied vectors")
    resolved["vector_width"] = width
    _limits(width, query_position, key_position)
    return _checked(experiment, resolved)


def estimate_rope_geometry(raw: Mapping[str, Any] | None = None) -> RopeGeometryResult:
    """Validate raw or resolved inputs, then calculate both RoPE scores."""
    experiment = _descriptor()
    resolved = resolve_rope_geometry(experiment, {} if raw is None else raw)
    query, key = _vector(resolved["u"], "u"), _vector(resolved["v"], "v")
    query_position = _position(resolved["query_position"], "query_position")
    key_position = _position(resolved["key_position"], "key_position")
    width = _width(query, key)
    _limits(width, query_position, key_position)
    rotated_query, rotated_key, frequencies, absolute, relative = _evaluate(
        query,
        key,
        query_position,
        key_position,
    )
    offset = key_position - query_position
    return RopeGeometryResult(
        rotated_query=rotated_query,
        rotated_key=rotated_key,
        frequencies=frequencies,
        position_offset=offset,
        absolute_position_score=absolute,
        relative_position_score=relative,
        vector_width=width,
        query_position=query_position,
        key_position=key_position,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            rotated_query,
            rotated_key,
            frequencies,
            offset,
            absolute,
            relative,
            width,
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == ROPE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged RoPE descriptor is missing")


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


def _vector(value: object, key: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)) or len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be a nonempty vector")
    items: list[float] = []
    for item in value:
        if type(item) not in {int, float} or isinstance(item, bool):
            raise ContractViolation("INVALID_PARAMETER", f"{key} contains a non-number")
        number = float(item)
        if not math.isfinite(number) or abs(number) > _MAX_ABS_ELEMENT:
            raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the supported domain")
        items.append(number)
    return tuple(items)


def _position(value: object, key: str) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a negative absolute position")
    if value > _MAX_POSITION:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds the declared position bound")
    return value


def _width(query: Sequence[float], key: Sequence[float]) -> int:
    if len(query) != len(key):
        raise ContractViolation("INVALID_PARAMETER", "query and key widths must match")
    width = len(query)
    if width < 1 or width % 2 != 0:
        raise ContractViolation("INVALID_PARAMETER", "vector width must be positive and even")
    if width > _MAX_WIDTH:
        raise ContractViolation("INVALID_PARAMETER", "vector width exceeds the declared bound")
    return width


def _limits(width: int, query_position: int, key_position: int) -> None:
    if query_position > _MAX_POSITION or key_position > _MAX_POSITION:
        raise ContractViolation("INVALID_PARAMETER", "an absolute position exceeds the declared bound")
    work = 3 * width + 2 * width + width // 2
    elements = 2 * width + width // 2 + 3
    serialized = elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "rope work exceeds the declared bound")
    if elements > _MAX_OUTPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "rope output exceeds the declared bound")
    if serialized > _MAX_SERIALIZED_BYTES:
        raise ContractViolation("INVALID_PARAMETER", "serialized rope result exceeds the declared bound")


def _evaluate(
    query: Sequence[float],
    key: Sequence[float],
    query_position: int,
    key_position: int,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], float, float]:
    frequencies = _frequencies(len(query))
    rotated_query = _rotate(query, query_position, frequencies)
    rotated_key = _rotate(key, key_position, frequencies)
    relative_key = _rotate(key, key_position - query_position, frequencies)
    absolute = _dot(rotated_query, rotated_key)
    relative = _dot(query, relative_key)
    return rotated_query, rotated_key, frequencies, absolute, relative


def _frequencies(width: int) -> tuple[float, ...]:
    values: list[float] = []
    for pair in range(width // 2):
        frequency = math.pow(_ROPE_BASE, -2.0 * pair / width)
        if not math.isfinite(frequency):
            raise ContractViolation("INVALID_PARAMETER", "rope arithmetic is outside the supported domain")
        values.append(frequency)
    return tuple(values)


def _rotate(vector: Sequence[float], position: int, frequencies: Sequence[float]) -> tuple[float, ...]:
    rotated: list[float] = []
    for pair, frequency in enumerate(frequencies):
        abscissa = vector[2 * pair]
        ordinate = vector[2 * pair + 1]
        angle = position * frequency
        cosine = math.cos(angle)
        sine = math.sin(angle)
        first = abscissa * cosine - ordinate * sine
        second = abscissa * sine + ordinate * cosine
        if not math.isfinite(first) or not math.isfinite(second):
            raise ContractViolation("INVALID_PARAMETER", "rope arithmetic is outside the supported domain")
        rotated.extend((first, second))
    return tuple(rotated)


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    total = 0.0
    for first, second in zip(left, right, strict=True):
        total += first * second
    if not math.isfinite(total):
        raise ContractViolation("INVALID_PARAMETER", "rope arithmetic is outside the supported domain")
    return total


def _outputs(
    rotated_query: Sequence[float],
    rotated_key: Sequence[float],
    frequencies: Sequence[float],
    offset: int,
    absolute: float,
    relative: float,
    width: int,
) -> tuple[OutputValue, ...]:
    return (
        _vector_table("rotated_query", rotated_query),
        _vector_table("rotated_key", rotated_key),
        _frequency_table(frequencies),
        _count("position_offset", offset),
        _score("absolute_position_score", absolute),
        _score("relative_position_score", relative),
        _count("vector_width", width),
        _count("frequency_count", width // 2),
    )


def _vector_table(output_id: str, values: Sequence[float]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=item, unit=None),
        )
        for index, item in enumerate(values)
    )
    return _table(output_id, ("coordinate_index", "value"), ("int", "finite_float"), rows)


def _frequency_table(values: Sequence[float]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=item, unit=None),
        )
        for index, item in enumerate(values)
    )
    return _table("frequencies", ("pair_index", "frequency"), ("int", "finite_float"), rows)


def _score(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=None),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
