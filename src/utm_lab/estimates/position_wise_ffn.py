"""Deterministic position-wise ReLU feed-forward network.

Shapes and aggregate limits are enforced before any matrix product. Arithmetic
is IEEE-754 binary64. Each token row is transformed by the same weights, and
each bias is broadcast across rows.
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
from utm_lab.contracts.units import FFN_EXPERIMENT_ID
from utm_lab.estimates import relu_ffn
from utm_lab.estimates.causal_attention import _count, _indexed_table

_MAX_ROWS = 8
_MAX_WIDTH = 8
_MAX_HIDDEN = 8
_MAX_ABS_ELEMENT = 1_000_000.0
_MAX_INPUT_ELEMENTS = 48
_MAX_WORK = 88
_MAX_STORAGE = 32
_MAX_OUTPUT_ELEMENTS = 36
_SERIALIZED_CELL_BYTES = 400
_SERIALIZED_OVERHEAD_BYTES = 8_192
_MAX_SERIALIZED_BYTES = 22_592
_LABEL = "deterministic position-wise ReLU feed-forward network"
_DERIVED_KEYS = ("token_count", "model_dimension", "hidden_dimension")
_RECORDED_ASSUMPTIONS = (
    "The same W1, b1, W2, and b2 are applied independently to every token row.",
    "Each bias is broadcast across rows. Z = X @ W1 + b1, H = maximum(Z, 0), and F = H @ W2 + b2.",
    "The final projection is affine and retains signed outputs.",
    "Results are deterministic reference calculations on the supplied inputs.",
    "Arithmetic is IEEE-754 binary64. Approximate comparisons use relative tolerance 1e-12 and absolute tolerance 1e-12.",
    (
        "Bounds: n, d, and d_ff at most 8; absolute entries at most 1000000; at most 48 input "
        "elements; work 2*n*d*d_ff + n*(2*d_ff + d) at most 88; intermediate Z and H storage "
        "2*n*d_ff at most 32; output elements for Z, H, and F at most 36; serialized estimate "
        "at most 22592 bytes."
    ),
)


class PositionWiseFfnResult(BaseModel):
    """Preactivation, ReLU activation, and the signed feed-forward output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preactivation: tuple[tuple[float, ...], ...]
    activation: tuple[tuple[float, ...], ...]
    output: tuple[tuple[float, ...], ...]
    token_count: StrictInt
    model_dimension: StrictInt
    hidden_dimension: StrictInt
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_position_wise_ffn(experiment: ExperimentDescriptor, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve one feed-forward request before multiplying any matrix."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    resolved = _checked(experiment, supplied)
    tokens = _matrix(resolved["x"], "x")
    first_weight = _matrix(resolved["w1"], "w1")
    second_weight = _matrix(resolved["w2"], "w2")
    first_bias = _vector(resolved["b1"], "b1")
    second_bias = _vector(resolved["b2"], "b2")
    token_count, model_dimension, hidden_dimension = _shapes(
        tokens, first_weight, first_bias, second_weight, second_bias
    )
    for name, size in zip(_DERIVED_KEYS, (token_count, model_dimension, hidden_dimension), strict=True):
        if claimed[name] is not None and claimed[name] != size:
            raise ContractViolation("INVALID_PARAMETER", f"{name} does not match the supplied matrices")
        resolved[name] = size
    _limits(tokens, first_weight, first_bias, second_weight, second_bias, token_count, model_dimension, hidden_dimension)
    return _checked(experiment, resolved)


def estimate_position_wise_ffn(raw: Mapping[str, Any] | None = None) -> PositionWiseFfnResult:
    """Validate raw or resolved inputs, then apply the position-wise ReLU network."""
    experiment = _descriptor()
    resolved = resolve_position_wise_ffn(experiment, {} if raw is None else raw)
    tokens = _matrix(resolved["x"], "x")
    first_weight = _matrix(resolved["w1"], "w1")
    second_weight = _matrix(resolved["w2"], "w2")
    first_bias = _vector(resolved["b1"], "b1")
    second_bias = _vector(resolved["b2"], "b2")
    token_count, model_dimension, hidden_dimension = _shapes(
        tokens, first_weight, first_bias, second_weight, second_bias
    )
    _limits(tokens, first_weight, first_bias, second_weight, second_bias, token_count, model_dimension, hidden_dimension)
    preactivation, activation, output = relu_ffn.position_wise_relu(
        tokens, first_weight, first_bias, second_weight, second_bias
    )
    return PositionWiseFfnResult(
        preactivation=preactivation,
        activation=activation,
        output=output,
        token_count=token_count,
        model_dimension=model_dimension,
        hidden_dimension=hidden_dimension,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(preactivation, activation, output, token_count, model_dimension, hidden_dimension),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == FFN_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged feed-forward descriptor is missing")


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


def _matrix(value: object, key: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)) or len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be a nonempty matrix")
    rows = [_vector(row, key) for row in value]
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a ragged matrix")
    return tuple(rows)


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


def _shapes(
    tokens: Sequence[Sequence[float]],
    first_weight: Sequence[Sequence[float]],
    first_bias: Sequence[float],
    second_weight: Sequence[Sequence[float]],
    second_bias: Sequence[float],
) -> tuple[int, int, int]:
    token_count = len(tokens)
    model_dimension = len(tokens[0])
    if len(first_weight) != model_dimension:
        raise ContractViolation("INVALID_PARAMETER", "W1 input dimension must match d")
    hidden_dimension = len(first_weight[0])
    if len(first_bias) != hidden_dimension:
        raise ContractViolation("INVALID_PARAMETER", "b1 width must match d_ff")
    if len(second_weight) != hidden_dimension:
        raise ContractViolation("INVALID_PARAMETER", "W2 input dimension must match d_ff")
    if len(second_weight[0]) != model_dimension:
        raise ContractViolation("INVALID_PARAMETER", "W2 output dimension must match d")
    if len(second_bias) != model_dimension:
        raise ContractViolation("INVALID_PARAMETER", "b2 width must match d")
    if token_count > _MAX_ROWS or model_dimension > _MAX_WIDTH or hidden_dimension > _MAX_HIDDEN:
        raise ContractViolation("INVALID_PARAMETER", "feed-forward dimensions exceed the declared bound")
    return token_count, model_dimension, hidden_dimension


def _limits(
    tokens: Sequence[Sequence[float]],
    first_weight: Sequence[Sequence[float]],
    first_bias: Sequence[float],
    second_weight: Sequence[Sequence[float]],
    second_bias: Sequence[float],
    token_count: int,
    model_dimension: int,
    hidden_dimension: int,
) -> None:
    inputs = (
        sum(len(row) for row in tokens)
        + sum(len(row) for row in first_weight)
        + len(first_bias)
        + sum(len(row) for row in second_weight)
        + len(second_bias)
    )
    work = 2 * token_count * model_dimension * hidden_dimension + token_count * (2 * hidden_dimension + model_dimension)
    storage = 2 * token_count * hidden_dimension
    elements = token_count * (2 * hidden_dimension + model_dimension)
    serialized = elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES
    if inputs > _MAX_INPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "feed-forward inputs exceed the declared element bound")
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "feed-forward work exceeds the declared bound")
    if storage > _MAX_STORAGE:
        raise ContractViolation("INVALID_PARAMETER", "feed-forward storage exceeds the declared bound")
    if elements > _MAX_OUTPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "feed-forward output exceeds the declared bound")
    if serialized > _MAX_SERIALIZED_BYTES:
        raise ContractViolation("INVALID_PARAMETER", "serialized feed-forward result exceeds the declared bound")


def _outputs(
    preactivation: Sequence[Sequence[float]],
    activation: Sequence[Sequence[float]],
    output: Sequence[Sequence[float]],
    token_count: int,
    model_dimension: int,
    hidden_dimension: int,
) -> tuple[OutputValue, ...]:
    return (
        _indexed_table("preactivation", "feature_index", "value", preactivation),
        _indexed_table("activation", "feature_index", "value", activation),
        _indexed_table("ffn_output", "feature_index", "value", output),
        _count("token_count", token_count),
        _count("model_dimension", model_dimension),
        _count("hidden_dimension", hidden_dimension),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
