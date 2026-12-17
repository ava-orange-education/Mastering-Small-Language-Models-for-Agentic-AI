"""Full-sequence and run-local KV-cache attention on one head.

Both paths use the same bias-free weights. The cached path prefills a strict
prefix, stores rotated keys in token order, and projects one new row at each
suffix step. A cache belongs to one run and is never reused.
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
from utm_lab.contracts.units import KV_PARITY_EXPERIMENT_ID
from utm_lab.estimates import causal_attention, rope_geometry, transformer_cell
from utm_lab.estimates.causal_attention import (
    _count,
    _indexed_table,
    _square_table,
    _table,
)

_MAX_TOKENS = 4
_MAX_DIMENSION = 4
_MAX_ABS_ELEMENT = 1_000_000.0
_MAX_INPUT_ELEMENTS = 32
_MAX_WORK = 135
_MAX_STORAGE = 49
_MAX_CACHE_ELEMENTS = 9
_MAX_OUTPUT_ELEMENTS = 51
_SERIALIZED_CELL_BYTES = 400
_SERIALIZED_OVERHEAD_BYTES = 8_192
_MAX_SERIALIZED_BYTES = 28_592
_LABEL = "deterministic full-sequence and run-local KV-cache attention"
_DERIVED_KEYS = ("token_count", "model_dimension", "key_dimension", "value_dimension")
_MATRIX_KEYS = ("x", "w_q", "w_k", "w_v")
_PATH_CODE = {"full": 0, "cached": 1}
_PROJECTION_CODE = {"q": 0, "k": 1, "v": 2}
_RECORDED_ASSUMPTIONS = (
    "One head uses the same bias-free W_Q, W_K, and W_V on the full path and the cached path.",
    "Full-sequence attention projects every token, scales scores by 1/sqrt(d_k), and applies a stable softmax over j <= i, including self. Future-key weights are exactly zero.",
    "The cached path prefills the first m rows, stores K and V in token order, then projects one new row at each later position and attends through the current token.",
    "When RoPE is enabled, Q and K rotate at absolute positions 0 through n-1 with adjacent pairs and base 10000. The cache stores the rotated key. V is not rotated, and earlier cached keys stay unchanged.",
    "Projection row counts are deterministic execution evidence. They are not a speed or memory-performance claim.",
    "Arithmetic is IEEE-754 binary64. Approximate comparisons use relative tolerance 1e-12 and absolute tolerance 1e-12.",
    "Bounds: n from 2 through 4; d, d_k, and d_v at most 4; 1 <= m < n; absolute entries at most 1000000; at most 32 input elements; work at most 135; intermediate storage at most 49; cache elements n*(d_k+d_v) at most 9; output elements at most 51; serialized estimate at most 28592 bytes.",
)


class ProjectionBatch(BaseModel):
    """Rows actually passed to one Q, K, or V projection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Literal["full", "cached"]
    projection: Literal["q", "k", "v"]
    rows: tuple[tuple[float, ...], ...]
    token_indexes: tuple[int, ...]


class KvCacheAttentionResult(BaseModel):
    """Both attention outputs, their difference, and one run's cache trace."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    full_output: tuple[tuple[float, ...], ...]
    cached_output: tuple[tuple[float, ...], ...]
    max_abs_difference: float
    full_weights: tuple[tuple[float, ...], ...]
    causal_permissions: tuple[tuple[bool, ...], ...]
    cache_lengths: tuple[int, ...]
    cache_keys: tuple[tuple[tuple[float, ...], ...], ...]
    cache_values: tuple[tuple[tuple[float, ...], ...], ...]
    projection_batches: tuple[ProjectionBatch, ...]
    token_count: StrictInt
    prefix_length: StrictInt
    model_dimension: StrictInt
    key_dimension: StrictInt
    value_dimension: StrictInt
    rope: StrictBool
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


class RunLocalKvCache:
    """K and V for a single run. Another run cannot see or append to it."""

    def __init__(self, token_capacity: int, key_dimension: int, value_dimension: int) -> None:
        self.token_capacity = token_capacity
        self.key_dimension = key_dimension
        self.value_dimension = value_dimension
        self._keys: list[tuple[float, ...]] = []
        self._values: list[tuple[float, ...]] = []
        self.steps: list[tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]] = []

    def begin_prefill(self, prefix_length: int) -> None:
        if prefix_length > self.token_capacity or self._element_count(self.token_capacity) > _MAX_CACHE_ELEMENTS:
            raise ContractViolation("INVALID_PARAMETER", "cache capacity exceeded before prefill")

    def append(self, key: Sequence[float], value: Sequence[float], position: int) -> None:
        if len(self._keys) != len(self._values):
            raise ContractViolation("INVALID_PARAMETER", "cached K and V lengths do not match")
        if position != len(self._keys):
            raise ContractViolation("INVALID_PARAMETER", "cached key position is not the next absolute position")
        if len(key) != self.key_dimension or len(value) != self.value_dimension:
            raise ContractViolation("INVALID_PARAMETER", "cached K/V shapes do not match")
        if len(self._keys) + 1 > self.token_capacity or self._element_count(len(self._keys) + 1) > _MAX_CACHE_ELEMENTS:
            raise ContractViolation("INVALID_PARAMETER", "cache capacity exceeded before append")
        self._keys.append(tuple(float(item) for item in key))
        self._values.append(tuple(float(item) for item in value))

    def checkpoint(self) -> None:
        self.steps.append((tuple(self._keys), tuple(self._values)))

    def _element_count(self, tokens: int) -> int:
        return tokens * (self.key_dimension + self.value_dimension)


def resolve_kv_cache_attention(experiment: ExperimentDescriptor, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve one comparison before projecting a token or allocating a cache."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    resolved = _checked(experiment, supplied)
    parsed = _parse(resolved)
    sizes = _shapes(parsed)
    for name, size in zip(_DERIVED_KEYS, sizes, strict=True):
        if claimed[name] is not None and claimed[name] != size:
            raise ContractViolation("INVALID_PARAMETER", f"{name} does not match the supplied matrices")
        resolved[name] = size
    _limits(parsed, sizes)
    return _checked(experiment, resolved)


def estimate_kv_cache_attention(raw: Mapping[str, Any] | None = None) -> KvCacheAttentionResult:
    """Validate raw or resolved inputs, then compare the two attention paths."""
    experiment = _descriptor()
    resolved = resolve_kv_cache_attention(experiment, {} if raw is None else raw)
    parsed = _parse(resolved)
    sizes = _shapes(parsed)
    _limits(parsed, sizes)
    calculated = _evaluate(parsed)
    return KvCacheAttentionResult(
        **calculated,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(calculated),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == KV_PARITY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged KV-cache attention descriptor is missing")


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


def _parse(resolved: Mapping[str, Any]) -> dict[str, Any]:
    parsed: dict[str, Any] = {key: _matrix(resolved[key], key) for key in _MATRIX_KEYS}
    if type(resolved["prefix_length"]) is not int:
        raise ContractViolation("INVALID_PARAMETER", "prefix_length requires an int")
    if type(resolved["rope"]) is not bool:
        raise ContractViolation("INVALID_PARAMETER", "rope requires a bool")
    parsed["prefix_length"] = resolved["prefix_length"]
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


def _shapes(parsed: Mapping[str, Any]) -> tuple[int, int, int, int]:
    tokens = parsed["x"]
    token_count = len(tokens)
    model_dimension = len(tokens[0])
    if token_count < 2:
        raise ContractViolation("INVALID_PARAMETER", "sequence length must be at least 2")
    query = parsed["w_q"]
    key = parsed["w_k"]
    value = parsed["w_v"]
    if len(query) != model_dimension or len(key) != model_dimension or len(value) != model_dimension:
        raise ContractViolation("INVALID_PARAMETER", "projection input dimensions must match d")
    key_dimension = len(query[0])
    if len(key[0]) != key_dimension:
        raise ContractViolation("INVALID_PARAMETER", "query and key widths must match")
    value_dimension = len(value[0])
    prefix = parsed["prefix_length"]
    if prefix < 1 or prefix >= token_count:
        raise ContractViolation("INVALID_PARAMETER", "prefix length must satisfy 1 <= m < n")
    if max(token_count, model_dimension, key_dimension, value_dimension) > _MAX_DIMENSION:
        raise ContractViolation("INVALID_PARAMETER", "kv-cache dimensions exceed the declared bound")
    if parsed["rope"] and key_dimension % 2 != 0:
        raise ContractViolation("INVALID_PARAMETER", "RoPE requires an even key width")
    return token_count, model_dimension, key_dimension, value_dimension


def _limits(parsed: Mapping[str, Any], sizes: tuple[int, int, int, int]) -> None:
    token_count, model_dimension, key_dimension, value_dimension = sizes
    prefix = parsed["prefix_length"]
    rope = parsed["rope"]
    inputs = sum(len(row) for key in _MATRIX_KEYS for row in parsed[key])
    work = _work(token_count, model_dimension, key_dimension, value_dimension, prefix, rope)
    storage = _storage(token_count, key_dimension, value_dimension, prefix)
    cache_elements = token_count * (key_dimension + value_dimension)
    elements = _output_elements(token_count, value_dimension, prefix)
    serialized = elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES
    if inputs > _MAX_INPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "kv-cache inputs exceed the declared element bound")
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "kv-cache work exceeds the declared bound")
    if storage > _MAX_STORAGE:
        raise ContractViolation("INVALID_PARAMETER", "kv-cache storage exceeds the declared bound")
    if cache_elements > _MAX_CACHE_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "kv-cache capacity exceeds the declared bound")
    if elements > _MAX_OUTPUT_ELEMENTS or serialized > _MAX_SERIALIZED_BYTES:
        raise ContractViolation("INVALID_PARAMETER", "serialized kv-cache result exceeds the declared bound")


def _work(
    token_count: int,
    model_dimension: int,
    key_dimension: int,
    value_dimension: int,
    prefix: int,
    rope: bool,
) -> int:
    full = (
        2 * token_count * model_dimension * key_dimension
        + token_count * model_dimension * value_dimension
        + token_count * token_count * key_dimension
        + token_count * token_count * value_dimension
        + (2 * token_count * key_dimension if rope else 0)
    )
    cached_prefix = (
        2 * prefix * model_dimension * key_dimension
        + prefix * model_dimension * value_dimension
        + prefix * prefix * key_dimension
        + prefix * prefix * value_dimension
        + (2 * prefix * key_dimension if rope else 0)
    )
    suffix = 0
    for position in range(prefix, token_count):
        length = position + 1
        suffix += (
            2 * model_dimension * key_dimension
            + model_dimension * value_dimension
            + length * key_dimension
            + length * value_dimension
            + (2 * key_dimension if rope else 0)
        )
    return full + cached_prefix + suffix + token_count * value_dimension


def _storage(token_count: int, key_dimension: int, value_dimension: int, prefix: int) -> int:
    return (
        token_count * (3 * key_dimension + 2 * value_dimension)
        + 2 * token_count * token_count
        + prefix * prefix
        + token_count * value_dimension
    )


def _output_elements(token_count: int, value_dimension: int, prefix: int) -> int:
    return (
        2 * token_count * value_dimension
        + 2 * token_count * token_count
        + 6 * token_count
        + (token_count - prefix + 1)
        + 6
    )


def _evaluate(parsed: Mapping[str, Any]) -> dict[str, Any]:
    batches: list[ProjectionBatch] = []
    full_output, weights, permissions = _full_path(parsed, batches)
    cache, cached_output = _cached_path(parsed, batches)
    difference = max(
        abs(left - right)
        for full_row, cached_row in zip(full_output, cached_output, strict=True)
        for left, right in zip(full_row, cached_row, strict=True)
    )
    if not math.isfinite(difference):
        raise ContractViolation("INVALID_PARAMETER", "kv-cache arithmetic is outside the supported domain")
    return {
        "full_output": full_output,
        "cached_output": cached_output,
        "max_abs_difference": float(difference),
        "full_weights": weights,
        "causal_permissions": permissions,
        "cache_lengths": tuple(len(keys) for keys, _values in cache.steps),
        "cache_keys": tuple(keys for keys, _values in cache.steps),
        "cache_values": tuple(values for _keys, values in cache.steps),
        "projection_batches": tuple(batches),
        "token_count": len(parsed["x"]),
        "prefix_length": parsed["prefix_length"],
        "model_dimension": len(parsed["x"][0]),
        "key_dimension": len(parsed["w_q"][0]),
        "value_dimension": len(parsed["w_v"][0]),
        "rope": parsed["rope"],
    }


def _full_path(
    parsed: Mapping[str, Any],
    batches: list[ProjectionBatch],
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...], tuple[tuple[bool, ...], ...]]:
    indexes = tuple(range(len(parsed["x"])))
    queries = _project(parsed["x"], parsed["w_q"], "full", "q", indexes, batches)
    keys = _project(parsed["x"], parsed["w_k"], "full", "k", indexes, batches)
    values = _project(parsed["x"], parsed["w_v"], "full", "v", indexes, batches)
    if parsed["rope"]:
        queries, keys = _rotate_rows(queries, keys, indexes)
    return _attend_matrix(queries, keys, values)


def _cached_path(
    parsed: Mapping[str, Any],
    batches: list[ProjectionBatch],
) -> tuple[RunLocalKvCache, tuple[tuple[float, ...], ...]]:
    tokens = parsed["x"]
    prefix = parsed["prefix_length"]
    cache = RunLocalKvCache(len(tokens), len(parsed["w_q"][0]), len(parsed["w_v"][0]))
    cache.begin_prefill(prefix)
    indexes = tuple(range(prefix))
    queries = _project(tokens[:prefix], parsed["w_q"], "cached", "q", indexes, batches)
    keys = _project(tokens[:prefix], parsed["w_k"], "cached", "k", indexes, batches)
    values = _project(tokens[:prefix], parsed["w_v"], "cached", "v", indexes, batches)
    if parsed["rope"]:
        queries, keys = _rotate_rows(queries, keys, indexes)
    prefix_output, _weights, _permissions = _attend_matrix(queries, keys, values)
    for position, key, value in zip(indexes, keys, values, strict=True):
        cache.append(key, value, position)
    cache.checkpoint()
    rows = list(prefix_output)
    for position in range(prefix, len(tokens)):
        step = (position,)
        query = _project(tokens[position : position + 1], parsed["w_q"], "cached", "q", step, batches)
        key = _project(tokens[position : position + 1], parsed["w_k"], "cached", "k", step, batches)
        value = _project(tokens[position : position + 1], parsed["w_v"], "cached", "v", step, batches)
        if parsed["rope"]:
            query, key = _rotate_rows(query, key, step)
        cache.append(key[0], value[0], position)
        cache.checkpoint()
        rows.append(_attend_query(query[0], cache.steps[-1][0], cache.steps[-1][1]))
    return cache, tuple(rows)


def _project(
    rows: Sequence[Sequence[float]],
    weight: Sequence[Sequence[float]],
    path: Literal["full", "cached"],
    projection: Literal["q", "k", "v"],
    token_indexes: tuple[int, ...],
    batches: list[ProjectionBatch],
) -> tuple[tuple[float, ...], ...]:
    recorded = tuple(tuple(float(item) for item in row) for row in rows)
    batches.append(
        ProjectionBatch(path=path, projection=projection, rows=recorded, token_indexes=token_indexes)
    )
    return transformer_cell._matmul(recorded, weight)


def _rotate_rows(
    queries: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
    positions: Sequence[int],
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    frequencies = rope_geometry._frequencies(len(queries[0]))
    rotated_queries = tuple(
        rope_geometry._rotate(row, position, frequencies)
        for row, position in zip(queries, positions, strict=True)
    )
    rotated_keys = tuple(
        rope_geometry._rotate(row, position, frequencies)
        for row, position in zip(keys, positions, strict=True)
    )
    return rotated_queries, rotated_keys


def _attend_matrix(
    queries: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...], tuple[tuple[bool, ...], ...]]:
    token_count = len(queries)
    permissions = tuple(
        tuple(column <= row for column in range(token_count)) for row in range(token_count)
    )
    weights = causal_attention.masked_softmax(transformer_cell._scaled_scores(queries, keys), permissions)
    return _mix(weights, values), weights, permissions


def _attend_query(
    query: Sequence[float],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
) -> tuple[float, ...]:
    permissions = (tuple(True for _key in keys),)
    weights = causal_attention.masked_softmax(transformer_cell._scaled_scores((query,), keys), permissions)
    return _mix(weights, values)[0]


def _mix(
    weights: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    product = np.asarray(weights, dtype=np.float64) @ np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(product)):
        raise ContractViolation("INVALID_PARAMETER", "kv-cache arithmetic is outside the supported domain")
    return tuple(tuple(float(item) for item in row) for row in product.tolist())


def _outputs(calculated: Mapping[str, Any]) -> tuple[OutputValue, ...]:
    permissions = tuple(
        tuple(1 if bit else 0 for bit in row) for row in calculated["causal_permissions"]
    )
    return (
        _indexed_table("full_output", "feature_index", "value", calculated["full_output"]),
        _indexed_table("cached_output", "feature_index", "value", calculated["cached_output"]),
        _square_table("full_weights", "weight", calculated["full_weights"], "finite_float"),
        _square_table("causal_permissions", "permitted", permissions, "int"),
        _cache_lengths(calculated["cache_lengths"]),
        _projection_rows(calculated["projection_batches"]),
        _difference(calculated["max_abs_difference"]),
        _count("token_count", calculated["token_count"]),
        _count("prefix_length", calculated["prefix_length"]),
        _count("model_dimension", calculated["model_dimension"]),
        _count("key_dimension", calculated["key_dimension"]),
        _count("value_dimension", calculated["value_dimension"]),
    )


def _cache_lengths(lengths: Sequence[int]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=length, unit="count"),
        )
        for index, length in enumerate(lengths)
    )
    return _table("cache_lengths", ("step_index", "length"), ("int", "int"), rows)


def _projection_rows(batches: Sequence[ProjectionBatch]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=_PATH_CODE[batch.path], unit=None),
            ScalarValue(state="finite", value=_PROJECTION_CODE[batch.projection], unit=None),
            ScalarValue(state="finite", value=batch_index, unit="index"),
            ScalarValue(state="finite", value=token_index, unit="index"),
        )
        for batch_index, batch in enumerate(batches)
        for token_index in batch.token_indexes
    )
    return _table(
        "projection_rows",
        ("path_code", "projection_code", "batch_index", "token_index"),
        ("int", "int", "int", "int"),
        rows,
    )


def _difference(value: float) -> OutputValue:
    return OutputValue(
        output_id="max_abs_difference",
        scalar=ScalarValue(state="finite", value=value, unit=None),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
