"""Deterministic single-head causal self-attention on supplied token rows.

Arithmetic uses IEEE-754 binary64. Approximate comparisons use relative
tolerance 1e-12 and absolute tolerance 1e-12. Derived matrices are allocated
only after the declared dimension, work, and serialized-size checks pass.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import ATTENTION_EXPERIMENT_ID

_MAX_DIMENSION = 8
_MAX_ABS_ELEMENT = 1_000_000.0
_MAX_WORK = 512
_MAX_OUTPUT_ELEMENTS = 256
_SERIALIZED_CELL_BYTES = 400
_SERIALIZED_OVERHEAD_BYTES = 8_192
_MAX_SERIALIZED_BYTES = 65_536
_TABLE_ROW_LIMIT = 64
_RELATIVE_TOLERANCE = 1e-12
_ABSOLUTE_TOLERANCE = 1e-12
_LABEL = "deterministic single-head causal self-attention"
_MATRIX_KEYS = ("x", "w_q", "w_k", "w_v")
_RECORDED_ASSUMPTIONS = (
    "X holds supplied normalized token rows. The projections have no biases.",
    "For query row i, key j is permitted exactly when j <= i, including self.",
    "Mask value 1 permits a key and 0 forbids it. Forbidden attention weights are exactly zero.",
    "Scaled scores stay finite. The mask, not a nonfinite logit, identifies forbidden positions.",
    "Attention uses a stable row softmax: each permitted row subtracts its maximum before exponentiation.",
    "Results are deterministic reference calculations on the supplied inputs.",
    (
        "Arithmetic is IEEE-754 binary64. Approximate comparisons use relative tolerance "
        "1e-12 and absolute tolerance 1e-12."
    ),
    (
        "Dimensions n, d, d_k, and d_v are positive and at most 8. Absolute input elements "
        "are at most 1000000. Projection and attention work is at most 512. Output elements "
        "are at most 256, and the estimated serialized result is at most 65536 bytes."
    ),
    "Value-projection shape follows corrections PC-029 and PC-044. d_v is the width of W_V.",
)


class CausalAttentionResult(BaseModel):
    """Scaled scores, causal mask, attention weights, and the value output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scores: tuple[tuple[float, ...], ...]
    mask: tuple[tuple[bool, ...], ...]
    weights: tuple[tuple[float, ...], ...]
    output: tuple[tuple[float, ...], ...]
    token_count: StrictInt
    model_dimension: StrictInt
    key_dimension: StrictInt
    value_dimension: StrictInt
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def masked_softmax(logits: Sequence[Sequence[float]], permitted: Sequence[Sequence[bool]]) -> tuple[tuple[float, ...], ...]:
    """Normalize each row over its permitted logits. An empty row is rejected."""
    rows = tuple(tuple(float(value) for value in row) for row in logits)
    mask = tuple(tuple(bool(value) for value in row) for row in permitted)
    if not rows or any(len(row) == 0 for row in rows) or len(mask) != len(rows):
        raise ContractViolation("INVALID_PARAMETER", "attention logits must be a nonempty matrix")
    weights: list[tuple[float, ...]] = []
    for row, allowed in zip(rows, mask, strict=True):
        if len(allowed) != len(row):
            raise ContractViolation("INVALID_PARAMETER", "attention mask must match the logits")
        chosen = [value for value, keep in zip(row, allowed, strict=True) if keep]
        if not chosen:
            raise ContractViolation("INVALID_PARAMETER", "an attention row has no permitted keys")
        if any(not math.isfinite(value) for value in chosen):
            raise ContractViolation("INVALID_PARAMETER", "attention arithmetic is outside the supported domain")
        peak = max(chosen)
        total = 0.0
        scaled: list[float] = []
        for value in chosen:
            term = math.exp(value - peak)
            if not math.isfinite(term):
                raise ContractViolation("INVALID_PARAMETER", "attention arithmetic is outside the supported domain")
            scaled.append(term)
            total += term
        if total == 0.0 or not math.isfinite(total):
            raise ContractViolation("INVALID_PARAMETER", "attention normalization failed")
        cursor = 0
        normalized: list[float] = []
        for keep in allowed:
            if not keep:
                normalized.append(0.0)
                continue
            weight = scaled[cursor] / total
            cursor += 1
            if not math.isfinite(weight):
                raise ContractViolation("INVALID_PARAMETER", "attention arithmetic is outside the supported domain")
            normalized.append(weight)
        weights.append(tuple(normalized))
    return tuple(weights)


def resolve_causal_attention(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one attention request before allocating a derived matrix."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in (
        "token_count",
        "model_dimension",
        "key_dimension",
        "value_dimension",
    )}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    resolved = _checked(experiment, supplied)
    tokens, query, key, value = (_matrix(resolved[name], name) for name in _MATRIX_KEYS)
    dimensions = _dimensions(tokens, query, key, value)
    for name, size in zip(
        ("token_count", "model_dimension", "key_dimension", "value_dimension"),
        dimensions,
        strict=True,
    ):
        if claimed[name] is not None and claimed[name] != size:
            raise ContractViolation("INVALID_PARAMETER", f"{name} does not match the supplied matrices")
        resolved[name] = size
    _limits(*dimensions)
    return _checked(experiment, resolved)


def estimate_causal_attention(raw: Mapping[str, Any] | None = None) -> CausalAttentionResult:
    """Validate raw or resolved inputs, then calculate causal self-attention."""
    experiment = _descriptor()
    resolved = resolve_causal_attention(experiment, {} if raw is None else raw)
    tokens, query, key, value = (_matrix(resolved[name], name) for name in _MATRIX_KEYS)
    token_count, model_dimension, key_dimension, value_dimension = _dimensions(tokens, query, key, value)
    _limits(token_count, model_dimension, key_dimension, value_dimension)
    scores, mask, weights, output = _attend(tokens, query, key, value)
    return CausalAttentionResult(
        scores=scores,
        mask=mask,
        weights=weights,
        output=output,
        token_count=token_count,
        model_dimension=model_dimension,
        key_dimension=key_dimension,
        value_dimension=value_dimension,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(scores, mask, weights, output, token_count, model_dimension, key_dimension, value_dimension),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == ATTENTION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged causal-attention descriptor is missing")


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
    rows: list[tuple[float, ...]] = []
    width: int | None = None
    for row in value:
        if not isinstance(row, (list, tuple)) or isinstance(row, (str, bytes)) or len(row) == 0:
            raise ContractViolation("INVALID_PARAMETER", f"{key} must be a nonempty matrix")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a ragged matrix")
        checked: list[float] = []
        for item in row:
            if type(item) not in {int, float} or isinstance(item, bool):
                raise ContractViolation("INVALID_PARAMETER", f"{key} contains a non-number")
            number = float(item)
            if not math.isfinite(number) or abs(number) > _MAX_ABS_ELEMENT:
                raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the supported domain")
            checked.append(number)
        rows.append(tuple(checked))
    return tuple(rows)


def _dimensions(
    tokens: tuple[tuple[float, ...], ...],
    query: tuple[tuple[float, ...], ...],
    key: tuple[tuple[float, ...], ...],
    value: tuple[tuple[float, ...], ...],
) -> tuple[int, int, int, int]:
    token_count = len(tokens)
    model_dimension = len(tokens[0])
    if len(query) != model_dimension or len(key) != model_dimension or len(value) != model_dimension:
        raise ContractViolation("INVALID_PARAMETER", "projection input dimensions must match d")
    key_dimension = len(query[0])
    if len(key[0]) != key_dimension:
        raise ContractViolation("INVALID_PARAMETER", "query and key output dimensions must match")
    value_dimension = len(value[0])
    if min(token_count, model_dimension, key_dimension, value_dimension) < 1:
        raise ContractViolation("INVALID_PARAMETER", "n, d, d_k, and d_v must be positive")
    if max(token_count, model_dimension, key_dimension, value_dimension) > _MAX_DIMENSION:
        raise ContractViolation("INVALID_PARAMETER", "attention dimensions exceed the declared bound")
    return token_count, model_dimension, key_dimension, value_dimension


def _limits(token_count: int, model_dimension: int, key_dimension: int, value_dimension: int) -> None:
    work = (
        2 * token_count * model_dimension * key_dimension
        + token_count * model_dimension * value_dimension
        + token_count * token_count * key_dimension
        + token_count * token_count * value_dimension
    )
    elements = 3 * token_count * token_count + token_count * value_dimension
    serialized = elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "attention work exceeds the declared bound")
    if elements > _MAX_OUTPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "attention output exceeds the declared bound")
    if serialized > _MAX_SERIALIZED_BYTES:
        raise ContractViolation("INVALID_PARAMETER", "serialized attention result exceeds the declared bound")


def _attend(
    tokens: tuple[tuple[float, ...], ...],
    query: tuple[tuple[float, ...], ...],
    key: tuple[tuple[float, ...], ...],
    value: tuple[tuple[float, ...], ...],
) -> tuple[
    tuple[tuple[float, ...], ...],
    tuple[tuple[bool, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
]:
    token_count = len(tokens)
    key_dimension = len(query[0])
    states = np.asarray(tokens, dtype=np.float64)
    queries = states @ np.asarray(query, dtype=np.float64)
    keys = states @ np.asarray(key, dtype=np.float64)
    values = states @ np.asarray(value, dtype=np.float64)
    scores = (queries @ keys.T) / math.sqrt(key_dimension)
    if not np.all(np.isfinite(scores)):
        raise ContractViolation("INVALID_PARAMETER", "attention arithmetic is outside the supported domain")
    mask = tuple(
        tuple(column <= row for column in range(token_count))
        for row in range(token_count)
    )
    weights = masked_softmax(_rows(scores), mask)
    mixed = np.asarray(weights, dtype=np.float64) @ values
    if not np.all(np.isfinite(mixed)):
        raise ContractViolation("INVALID_PARAMETER", "attention arithmetic is outside the supported domain")
    return _rows(scores), mask, weights, _rows(mixed)


def _rows(matrix: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(item) for item in row) for row in matrix.tolist())


def _outputs(
    scores: tuple[tuple[float, ...], ...],
    mask: tuple[tuple[bool, ...], ...],
    weights: tuple[tuple[float, ...], ...],
    output: tuple[tuple[float, ...], ...],
    token_count: int,
    model_dimension: int,
    key_dimension: int,
    value_dimension: int,
) -> tuple[OutputValue, ...]:
    return (
        _square_table("scaled_scores", "scaled_score", scores, "finite_float"),
        _square_table(
            "causal_mask",
            "permitted",
            tuple(tuple(1 if bit else 0 for bit in row) for row in mask),
            "int",
        ),
        _square_table("attention_weights", "weight", weights, "finite_float"),
        _indexed_table("attention_output", "feature_index", "value", output),
        _count("token_count", token_count),
        _count("model_dimension", model_dimension),
        _count("key_dimension", key_dimension),
        _count("value_dimension", value_dimension),
    )


def _square_table(
    output_id: str,
    value_name: str,
    matrix: tuple[tuple[float | int, ...], ...],
    value_type: Literal["int", "finite_float"],
) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=row_index, unit="index"),
            ScalarValue(state="finite", value=column_index, unit="index"),
            ScalarValue(state="finite", value=item, unit=None),
        )
        for row_index, row in enumerate(matrix)
        for column_index, item in enumerate(row)
    )
    return _table(
        output_id,
        ("row_index", "column_index", value_name),
        ("int", "int", value_type),
        rows,
    )


def _indexed_table(
    output_id: str,
    feature_name: str,
    value_name: str,
    matrix: tuple[tuple[float, ...], ...],
) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=row_index, unit="index"),
            ScalarValue(state="finite", value=feature_index, unit="index"),
            ScalarValue(state="finite", value=item, unit=None),
        )
        for row_index, row in enumerate(matrix)
        for feature_index, item in enumerate(row)
    )
    return _table(
        output_id,
        ("row_index", feature_name, value_name),
        ("int", "int", "finite_float"),
        rows,
    )


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    value_types: tuple[str, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=column_ids,
            columns=tuple(
                ColumnSpec(column_id=column_id, value_type=value_type, unit=None)  # type: ignore[arg-type]
                for column_id, value_type in zip(column_ids, value_types, strict=True)
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
