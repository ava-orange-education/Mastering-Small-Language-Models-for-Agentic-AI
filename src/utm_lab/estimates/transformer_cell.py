"""Deterministic pre-norm transformer cell.

Stage order is LayerNorm, ordered multi-head causal attention, a residual,
LayerNorm, the position-wise ReLU feed-forward network, and a second residual.
Aggregate bounds are enforced before any primitive runs. The standalone
experiments keep their own admission limits.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import CELL_EXPERIMENT_ID
from utm_lab.estimates import causal_attention, normalization, relu_ffn, rope_geometry
from utm_lab.estimates.causal_attention import _count, _indexed_table, _table

_MAX_HEADS = 2
_MAX_DIMENSION = 4
_MAX_ABS_ELEMENT = 1_000_000.0
_MIN_EPSILON = 1e-6
_MAX_EPSILON = 1_000_000.0
_MAX_INPUT_ELEMENTS = 96
_MAX_WORK = 188
_MAX_STORAGE = 80
_MAX_OUTPUT_ELEMENTS = 66
_SERIALIZED_CELL_BYTES = 400
_SERIALIZED_OVERHEAD_BYTES = 8_192
_MAX_SERIALIZED_BYTES = 34_592
_LABEL = "deterministic pre-norm transformer cell"
_DERIVED_KEYS = (
    "token_count",
    "head_count",
    "model_dimension",
    "key_dimension",
    "value_dimension",
    "hidden_dimension",
)
_MATRIX_KEYS = ("x", "w_q", "w_k", "w_v", "w_o", "w1", "w2")
_VECTOR_KEYS = ("ln1_gamma", "ln1_beta", "ln2_gamma", "ln2_beta", "b1", "b2")
_RECORDED_ASSUMPTIONS = (
    "Stage order is N1 = LN1(X), A_out = O_attn(N1), X_attn = X + A_out, N2 = LN2(X_attn), F = FFN(N2), and X_out = X_attn + F.",
    "LN1 and LN2 use separate gamma, beta, and epsilon. Each uses row-wise population variance, and positive epsilon stays inside the square root.",
    "Heads keep declared order. The attention output projection may be nonsquare. Key j is permitted for query i exactly when j <= i, including self, and a forbidden weight is exactly zero.",
    "When RoPE is enabled, projected Q and K are rotated at positions 0 through n-1 with adjacent pairs and base 10000 before scaled scores. Projected V is unchanged. RoPE requires an even key width.",
    "Arithmetic is IEEE-754 binary64. Approximate comparisons use relative tolerance 1e-12 and absolute tolerance 1e-12.",
    "Work = 2*(4*n*d+2*n) + h*(2*n*d*d_k + n*d*d_v + n*n*d_k + n*n*d_v + rope) + n*h*d_v*d + 2*n*d*d_ff + n*(2*d_ff+d) + 2*n*d. rope is 2*n*d_k when enabled and 0 otherwise.",
    "Bounds: at most 2 heads; n, d, d_k, d_v, and d_ff at most 4; absolute entries at most 1000000; epsilon from 0.000001 through 1000000; at most 96 input elements; work at most 188; intermediate storage at most 80; output elements at most 66; serialized estimate at most 34592 bytes.",
)


class PreNormCellResult(BaseModel):
    """Inspectable stage matrices for one pre-norm cell."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ln1: tuple[tuple[float, ...], ...]
    ln1_statistics: tuple[tuple[float, float, float], ...]
    attention_output: tuple[tuple[float, ...], ...]
    head_weights: tuple[tuple[tuple[float, ...], ...], ...]
    causal_permissions: tuple[tuple[tuple[bool, ...], ...], ...]
    attention_residual: tuple[tuple[float, ...], ...]
    ln2: tuple[tuple[float, ...], ...]
    ln2_statistics: tuple[tuple[float, float, float], ...]
    preactivation: tuple[tuple[float, ...], ...]
    activation: tuple[tuple[float, ...], ...]
    ffn_output: tuple[tuple[float, ...], ...]
    cell_output: tuple[tuple[float, ...], ...]
    token_count: StrictInt
    head_count: StrictInt
    model_dimension: StrictInt
    key_dimension: StrictInt
    value_dimension: StrictInt
    hidden_dimension: StrictInt
    rope: StrictBool
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_pre_norm_cell(experiment: ExperimentDescriptor, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve one cell before normalization, rotation, attention, or the FFN."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    for key in ("ln1_epsilon", "ln2_epsilon"):
        if key in supplied:
            supplied[key] = _epsilon(supplied[key], key)
    resolved = _checked(experiment, supplied)
    parsed = _parse(resolved)
    sizes = _shapes(parsed)
    for name, size in zip(_DERIVED_KEYS, sizes, strict=True):
        if claimed[name] is not None and claimed[name] != size:
            raise ContractViolation("INVALID_PARAMETER", f"{name} does not match the supplied matrices")
        resolved[name] = size
    _limits(parsed, sizes)
    return _checked(experiment, resolved)


def estimate_pre_norm_cell(raw: Mapping[str, Any] | None = None) -> PreNormCellResult:
    """Validate raw or resolved inputs, then run the pre-norm cell."""
    experiment = _descriptor()
    resolved = resolve_pre_norm_cell(experiment, {} if raw is None else raw)
    parsed = _parse(resolved)
    sizes = _shapes(parsed)
    _limits(parsed, sizes)
    calculated = _evaluate(parsed)
    return PreNormCellResult(
        **calculated,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(calculated),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CELL_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged pre-norm cell descriptor is missing")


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


def _epsilon(value: object, key: str) -> float:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is bool or type(value) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a float")
    number = float(value)
    if not math.isfinite(number) or number < _MIN_EPSILON or number > _MAX_EPSILON:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be positive and inside the supported range")
    return number


def _parse(resolved: Mapping[str, Any]) -> dict[str, Any]:
    parsed: dict[str, Any] = {key: _matrix(resolved[key], key) for key in _MATRIX_KEYS}
    parsed.update({key: _vector(resolved[key], key) for key in _VECTOR_KEYS})
    parsed["ln1_epsilon"] = _epsilon(resolved["ln1_epsilon"], "ln1_epsilon")
    parsed["ln2_epsilon"] = _epsilon(resolved["ln2_epsilon"], "ln2_epsilon")
    if type(resolved["rope"]) is not bool:
        raise ContractViolation("INVALID_PARAMETER", "rope requires a bool")
    parsed["rope"] = resolved["rope"]
    return parsed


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
        if type(item) is bool or type(item) not in {int, float}:
            raise ContractViolation("INVALID_PARAMETER", f"{key} contains a non-number")
        number = float(item)
        if not math.isfinite(number) or abs(number) > _MAX_ABS_ELEMENT:
            raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the supported domain")
        items.append(number)
    return tuple(items)


def _shapes(parsed: Mapping[str, Any]) -> tuple[int, int, int, int, int, int]:
    tokens = parsed["x"]
    token_count = len(tokens)
    model_dimension = len(tokens[0])
    _affine(parsed["ln1_gamma"], parsed["ln1_beta"], model_dimension, "LN1")
    _affine(parsed["ln2_gamma"], parsed["ln2_beta"], model_dimension, "LN2")
    heads = _heads(parsed, model_dimension)
    key_dimension = len(heads[0]["w_q"][0])
    value_dimension = len(heads[0]["w_v"][0])
    hidden_dimension = _ffn_shapes(parsed, model_dimension)
    head_count = len(heads)
    if (
        head_count > _MAX_HEADS
        or max(token_count, model_dimension, key_dimension, value_dimension, hidden_dimension) > _MAX_DIMENSION
    ):
        raise ContractViolation("INVALID_PARAMETER", "transformer dimensions exceed the declared bound")
    if parsed["rope"] and key_dimension % 2 != 0:
        raise ContractViolation("INVALID_PARAMETER", "RoPE requires an even Q/K head width")
    parsed["heads"] = heads
    return token_count, head_count, model_dimension, key_dimension, value_dimension, hidden_dimension


def _affine(gamma: Sequence[float], beta: Sequence[float], width: int, label: str) -> None:
    if len(gamma) != width or len(beta) != width:
        raise ContractViolation("INVALID_PARAMETER", f"{label} gamma and beta widths must match d")


def _heads(
    parsed: Mapping[str, Any],
    model_dimension: int,
) -> tuple[dict[str, tuple[tuple[float, ...], ...]], ...]:
    counts = {key: divmod(len(parsed[key]), model_dimension) for key in ("w_q", "w_k", "w_v")}
    if any(remainder != 0 or count < 1 for count, remainder in counts.values()):
        raise ContractViolation("INVALID_PARAMETER", "projection input dimensions must match d")
    head_count = counts["w_q"][0]
    if any(count != head_count for count, _remainder in counts.values()):
        raise ContractViolation("INVALID_PARAMETER", "projection input dimensions must match d")
    blocks: list[dict[str, tuple[tuple[float, ...], ...]]] = []
    key_dimension: int | None = None
    value_dimension: int | None = None
    for index in range(head_count):
        start = index * model_dimension
        stop = start + model_dimension
        query = parsed["w_q"][start:stop]
        key = parsed["w_k"][start:stop]
        value = parsed["w_v"][start:stop]
        if key_dimension is None:
            key_dimension = len(query[0])
            value_dimension = len(value[0])
        if len(query[0]) != key_dimension or len(key[0]) != key_dimension or len(value[0]) != value_dimension:
            raise ContractViolation("INVALID_PARAMETER", "head dimensions must agree")
        blocks.append({"w_q": query, "w_k": key, "w_v": value})
    projection = parsed["w_o"]
    if len(projection) != head_count * len(blocks[0]["w_v"][0]):
        raise ContractViolation("INVALID_PARAMETER", "W_O must have h*d_v rows")
    if len(projection[0]) != model_dimension:
        raise ContractViolation("INVALID_PARAMETER", "W_O must have d columns")
    return tuple(blocks)


def _ffn_shapes(parsed: Mapping[str, Any], model_dimension: int) -> int:
    if len(parsed["w1"]) != model_dimension:
        raise ContractViolation("INVALID_PARAMETER", "W1 input dimension must match d")
    hidden_dimension = len(parsed["w1"][0])
    if len(parsed["b1"]) != hidden_dimension:
        raise ContractViolation("INVALID_PARAMETER", "b1 width must match d_ff")
    if len(parsed["w2"]) != hidden_dimension:
        raise ContractViolation("INVALID_PARAMETER", "W2 input dimension must match d_ff")
    if len(parsed["w2"][0]) != model_dimension:
        raise ContractViolation("INVALID_PARAMETER", "W2 output dimension must match d")
    if len(parsed["b2"]) != model_dimension:
        raise ContractViolation("INVALID_PARAMETER", "b2 width must match d")
    return hidden_dimension


def _limits(parsed: Mapping[str, Any], sizes: tuple[int, int, int, int, int, int]) -> None:
    token_count, head_count, model_dimension, key_dimension, value_dimension, hidden_dimension = sizes
    inputs = _input_elements(parsed)
    rope_work = 2 * token_count * key_dimension if parsed["rope"] else 0
    head_work = (
        2 * token_count * model_dimension * key_dimension
        + token_count * model_dimension * value_dimension
        + token_count * token_count * key_dimension
        + token_count * token_count * value_dimension
        + rope_work
    )
    norm_work = 4 * token_count * model_dimension + 2 * token_count
    ffn_work = (
        2 * token_count * model_dimension * hidden_dimension
        + token_count * (2 * hidden_dimension + model_dimension)
    )
    work = (
        2 * norm_work
        + head_count * head_work
        + token_count * head_count * value_dimension * model_dimension
        + ffn_work
        + 2 * token_count * model_dimension
    )
    storage = (
        6 * token_count * model_dimension
        + 2 * head_count * token_count * (key_dimension + value_dimension + token_count)
        + 2 * token_count * hidden_dimension
    )
    elements = (
        6 * token_count * model_dimension
        + 6 * token_count
        + 2 * head_count * token_count * token_count
        + 2 * token_count * hidden_dimension
        + 6
    )
    serialized = elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES
    if inputs > _MAX_INPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "transformer inputs exceed the declared element bound")
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "transformer work exceeds the declared bound")
    if storage > _MAX_STORAGE:
        raise ContractViolation("INVALID_PARAMETER", "transformer storage exceeds the declared bound")
    if elements > _MAX_OUTPUT_ELEMENTS or serialized > _MAX_SERIALIZED_BYTES:
        raise ContractViolation("INVALID_PARAMETER", "serialized transformer result exceeds the declared bound")


def _input_elements(parsed: Mapping[str, Any]) -> int:
    total = 2
    for key in _MATRIX_KEYS:
        total += sum(len(row) for row in parsed[key])
    for key in _VECTOR_KEYS:
        total += len(parsed[key])
    return total


def _evaluate(parsed: Mapping[str, Any]) -> dict[str, Any]:
    first_norm, first_stats = _normalize(
        parsed["x"], parsed["ln1_gamma"], parsed["ln1_beta"], parsed["ln1_epsilon"]
    )
    head_weights, permissions, attention = _attend(first_norm, parsed["heads"], parsed["w_o"], parsed["rope"])
    attention_residual = _add(parsed["x"], attention)
    second_norm, second_stats = _normalize(
        attention_residual, parsed["ln2_gamma"], parsed["ln2_beta"], parsed["ln2_epsilon"]
    )
    preactivation, activation, projected = relu_ffn.position_wise_relu(
        second_norm, parsed["w1"], parsed["b1"], parsed["w2"], parsed["b2"]
    )
    cell_output = _add(attention_residual, projected)
    token_count = len(parsed["x"])
    return {
        "ln1": first_norm,
        "ln1_statistics": first_stats,
        "attention_output": attention,
        "head_weights": head_weights,
        "causal_permissions": permissions,
        "attention_residual": attention_residual,
        "ln2": second_norm,
        "ln2_statistics": second_stats,
        "preactivation": preactivation,
        "activation": activation,
        "ffn_output": projected,
        "cell_output": cell_output,
        "token_count": token_count,
        "head_count": len(parsed["heads"]),
        "model_dimension": len(parsed["x"][0]),
        "key_dimension": len(parsed["heads"][0]["w_q"][0]),
        "value_dimension": len(parsed["heads"][0]["w_v"][0]),
        "hidden_dimension": len(parsed["b1"]),
        "rope": parsed["rope"],
    }


def _normalize(
    tokens: Sequence[Sequence[float]],
    gamma: Sequence[float],
    beta: Sequence[float],
    epsilon: float,
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, float, float], ...]]:
    normalized: list[tuple[float, ...]] = []
    statistics: list[tuple[float, float, float]] = []
    for token in tokens:
        row = normalization.layer_norm_row(token, gamma, beta, epsilon)
        normalized.append(row.output)
        statistics.append((row.mean, row.variance, row.denominator))
    return tuple(normalized), tuple(statistics)


def _attend(
    tokens: Sequence[Sequence[float]],
    heads: Sequence[Mapping[str, Sequence[Sequence[float]]]],
    output_projection: Sequence[Sequence[float]],
    rope: bool,
) -> tuple[
    tuple[tuple[tuple[float, ...], ...], ...],
    tuple[tuple[tuple[bool, ...], ...], ...],
    tuple[tuple[float, ...], ...],
]:
    weights: list[tuple[tuple[float, ...], ...]] = []
    permissions: list[tuple[tuple[bool, ...], ...]] = []
    head_outputs: list[tuple[tuple[float, ...], ...]] = []
    for head in heads:
        head_weights, mask, output = _one_head(tokens, head["w_q"], head["w_k"], head["w_v"], rope)
        weights.append(head_weights)
        permissions.append(mask)
        head_outputs.append(output)
    concatenated = tuple(
        tuple(value for output in head_outputs for value in output[row])
        for row in range(len(tokens))
    )
    projected = _matmul(concatenated, output_projection)
    return tuple(weights), tuple(permissions), projected


def _one_head(
    tokens: Sequence[Sequence[float]],
    query: Sequence[Sequence[float]],
    key: Sequence[Sequence[float]],
    value: Sequence[Sequence[float]],
    rope: bool,
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[bool, ...], ...], tuple[tuple[float, ...], ...]]:
    queries = _matmul(tokens, query)
    keys = _matmul(tokens, key)
    values = _matmul(tokens, value)
    if rope:
        frequencies = rope_geometry._frequencies(len(queries[0]))
        queries = tuple(
            rope_geometry._rotate(row, position, frequencies) for position, row in enumerate(queries)
        )
        keys = tuple(rope_geometry._rotate(row, position, frequencies) for position, row in enumerate(keys))
    token_count = len(tokens)
    mask = tuple(tuple(column <= row for column in range(token_count)) for row in range(token_count))
    weights = causal_attention.masked_softmax(_scaled_scores(queries, keys), mask)
    mixed = _matmul(weights, values)
    return weights, mask, mixed


def _scaled_scores(
    queries: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    product = np.asarray(queries, dtype=np.float64) @ np.asarray(keys, dtype=np.float64).T
    product /= math.sqrt(len(queries[0]))
    if not np.all(np.isfinite(product)):
        raise ContractViolation("INVALID_PARAMETER", "transformer arithmetic is outside the supported domain")
    return tuple(tuple(float(item) for item in row) for row in product.tolist())


def _matmul(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    product = np.asarray(left, dtype=np.float64) @ np.asarray(right, dtype=np.float64)
    if not np.all(np.isfinite(product)):
        raise ContractViolation("INVALID_PARAMETER", "transformer arithmetic is outside the supported domain")
    return tuple(tuple(float(item) for item in row) for row in product.tolist())


def _add(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    if len(left) != len(right) or any(len(row) != len(other) for row, other in zip(left, right, strict=True)):
        raise ContractViolation("INVALID_PARAMETER", "residual widths must match d")
    rows = tuple(
        tuple(first + second for first, second in zip(row, other, strict=True))
        for row, other in zip(left, right, strict=True)
    )
    if any(not math.isfinite(value) for row in rows for value in row):
        raise ContractViolation("INVALID_PARAMETER", "transformer arithmetic is outside the supported domain")
    return rows


def _outputs(calculated: Mapping[str, Any]) -> tuple[OutputValue, ...]:
    return (
        _indexed_table("ln1_normalized", "feature_index", "value", calculated["ln1"]),
        _statistics("ln1_statistics", calculated["ln1_statistics"]),
        _indexed_table("attention_output", "feature_index", "value", calculated["attention_output"]),
        _head_table("head_weights", "weight", calculated["head_weights"], "finite_float"),
        _head_table("causal_permissions", "permitted", _permission_bits(calculated["causal_permissions"]), "int"),
        _indexed_table("attention_residual", "feature_index", "value", calculated["attention_residual"]),
        _indexed_table("ln2_normalized", "feature_index", "value", calculated["ln2"]),
        _statistics("ln2_statistics", calculated["ln2_statistics"]),
        _indexed_table("ffn_preactivation", "feature_index", "value", calculated["preactivation"]),
        _indexed_table("ffn_activation", "feature_index", "value", calculated["activation"]),
        _indexed_table("ffn_output", "feature_index", "value", calculated["ffn_output"]),
        _indexed_table("cell_output", "feature_index", "value", calculated["cell_output"]),
        _count("token_count", calculated["token_count"]),
        _count("head_count", calculated["head_count"]),
        _count("model_dimension", calculated["model_dimension"]),
        _count("key_dimension", calculated["key_dimension"]),
        _count("value_dimension", calculated["value_dimension"]),
        _count("hidden_dimension", calculated["hidden_dimension"]),
    )


def _statistics(output_id: str, rows: Sequence[tuple[float, float, float]]) -> OutputValue:
    payload = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=mean, unit=None),
            ScalarValue(state="finite", value=variance, unit=None),
            ScalarValue(state="finite", value=denominator, unit=None),
        )
        for index, (mean, variance, denominator) in enumerate(rows)
    )
    return _table(
        output_id,
        ("row_index", "mean", "variance", "denominator"),
        ("int", "finite_float", "finite_float", "finite_float"),
        payload,
    )


def _head_table(
    output_id: str,
    value_name: str,
    heads: Sequence[Sequence[Sequence[float | int]]],
    value_type: Literal["int", "finite_float"],
) -> OutputValue:
    payload = tuple(
        (
            ScalarValue(state="finite", value=head_index, unit="index"),
            ScalarValue(state="finite", value=query_index, unit="index"),
            ScalarValue(state="finite", value=key_index, unit="index"),
            ScalarValue(state="finite", value=item, unit=None),
        )
        for head_index, matrix in enumerate(heads)
        for query_index, row in enumerate(matrix)
        for key_index, item in enumerate(row)
    )
    return _table(
        output_id,
        ("head_index", "query_index", "key_index", value_name),
        ("int", "int", "int", value_type),
        payload,
    )


def _permission_bits(
    permissions: Sequence[Sequence[Sequence[bool]]],
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    return tuple(
        tuple(tuple(1 if bit else 0 for bit in row) for row in matrix)
        for matrix in permissions
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
