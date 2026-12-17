"""Deterministic multi-head causal self-attention on supplied token rows.

Each head reuses the single-head projection, scaling, causal mask, and stable
softmax. Aggregate head, storage, work, and output bounds are enforced before
any head projection is allocated. Arithmetic is IEEE-754 binary64.
"""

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
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import MULTI_HEAD_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import (
    _count,
    _indexed_table,
    _matrix,
    _table,
)

_MAX_HEADS = 4
_MAX_DIMENSION = 8
_MAX_INPUT_ELEMENTS = 96
_MAX_INTERMEDIATE_ELEMENTS = 256
_MAX_WORK = 160
_MAX_OUTPUT_ELEMENTS = 64
_SERIALIZED_CELL_BYTES = 400
_SERIALIZED_OVERHEAD_BYTES = 8_192
_MAX_SERIALIZED_BYTES = 65_536
_LABEL = "deterministic multi-head causal self-attention"
_DERIVED_KEYS = (
    "head_count",
    "token_count",
    "model_dimension",
    "key_dimension",
    "value_dimension",
    "concatenated_dimension",
)
_STACKED_KEYS = ("w_q", "w_k", "w_v")
_RECORDED_ASSUMPTIONS = (
    "Every head receives the same supplied normalized token rows. Projections and the output projection have no biases.",
    "Heads are applied in declared order and share d_k and d_v. Head i occupies concatenated features [i*d_v, (i+1)*d_v).",
    "Each head permits key j for query i exactly when j <= i, including self, and uses a stable row softmax.",
    "H is the feature-axis concatenation of the head outputs. O_attn = H @ W_O. h*d_v may differ from d.",
    "Results are deterministic reference calculations on the supplied inputs.",
    "Arithmetic is IEEE-754 binary64. Approximate comparisons use relative tolerance 1e-12 and absolute tolerance 1e-12.",
    (
        "Aggregate bounds cover every head: at most 4 heads; n, d, d_k, and d_v at most 8; "
        "at most 96 input elements; at most 256 intermediate elements; at most 160 work "
        "operations including the output projection; at most 64 output elements; serialized "
        "estimate at most 65536 bytes. Fitting a single-head bound is not sufficient."
    ),
)


class MultiHeadAttentionResult(BaseModel):
    """Concatenated head outputs and the projected multi-head result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    concatenated: tuple[tuple[float, ...], ...]
    output: tuple[tuple[float, ...], ...]
    feature_blocks: tuple[tuple[int, int, int], ...]
    token_count: StrictInt
    head_count: StrictInt
    model_dimension: StrictInt
    key_dimension: StrictInt
    value_dimension: StrictInt
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_multi_head_attention(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one multi-head request before allocating a head projection."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    heads = supplied.pop("heads", None)
    if heads is not None:
        if any(key in supplied for key in _STACKED_KEYS):
            raise ContractViolation("INVALID_PARAMETER", "heads conflict with stacked projections")
        if "x" not in supplied:
            raise ContractViolation("INVALID_PARAMETER", "x must be a nonempty matrix")
        model_dimension = len(_matrix(supplied["x"], "x")[0])
        supplied.update(_stack_heads(heads, model_dimension))
    resolved = _checked(experiment, supplied)
    parsed = _parse(resolved)
    dimensions = _dimensions(parsed)
    for name, size in zip(_DERIVED_KEYS, dimensions, strict=True):
        if claimed[name] is not None and claimed[name] != size:
            raise ContractViolation("INVALID_PARAMETER", f"{name} does not match the supplied matrices")
        resolved[name] = size
    _limits(parsed)
    return _checked(experiment, resolved)


def estimate_multi_head_attention(raw: Mapping[str, Any] | None = None) -> MultiHeadAttentionResult:
    """Validate raw or resolved inputs, then calculate multi-head attention."""
    experiment = _descriptor()
    resolved = resolve_multi_head_attention(experiment, {} if raw is None else raw)
    parsed = _parse(resolved)
    _limits(parsed)
    concatenated, output, blocks = _combine(parsed)
    token_count, head_count, model_dimension, key_dimension, value_dimension, _width = _dimensions(parsed)
    return MultiHeadAttentionResult(
        concatenated=concatenated,
        output=output,
        feature_blocks=blocks,
        token_count=token_count,
        head_count=head_count,
        model_dimension=model_dimension,
        key_dimension=key_dimension,
        value_dimension=value_dimension,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            concatenated,
            output,
            blocks,
            token_count,
            head_count,
            model_dimension,
            key_dimension,
            value_dimension,
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == MULTI_HEAD_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged multi-head attention descriptor is missing")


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


def _stack_heads(heads: object, model_dimension: int) -> dict[str, tuple[tuple[float, ...], ...]]:
    if not isinstance(heads, (list, tuple)) or isinstance(heads, (str, bytes)) or len(heads) == 0:
        raise ContractViolation("INVALID_PARAMETER", "at least one head is required")
    parsed: list[dict[str, tuple[tuple[float, ...], ...]]] = []
    for index, head in enumerate(heads):
        if not isinstance(head, Mapping):
            raise ContractViolation("INVALID_PARAMETER", "each head requires query, key, and value projections")
        unknown = set(head) - set(_STACKED_KEYS)
        if unknown or any(key not in head for key in _STACKED_KEYS):
            raise ContractViolation("INVALID_PARAMETER", "each head requires query, key, and value projections")
        parsed.append({key: _matrix(head[key], f"heads[{index}].{key}") for key in _STACKED_KEYS})
    key_dimension = len(parsed[0]["w_q"][0])
    value_dimension = len(parsed[0]["w_v"][0])
    for head in parsed:
        if any(len(head[key]) != model_dimension for key in _STACKED_KEYS):
            raise ContractViolation("INVALID_PARAMETER", "projection input dimensions must match d")
        if len(head["w_q"][0]) != key_dimension or len(head["w_k"][0]) != key_dimension:
            raise ContractViolation("INVALID_PARAMETER", "head dimensions must agree")
        if len(head["w_v"][0]) != value_dimension:
            raise ContractViolation("INVALID_PARAMETER", "head dimensions must agree")
    return {key: tuple(row for head in parsed for row in head[key]) for key in _STACKED_KEYS}


def _parse(resolved: Mapping[str, Any]) -> dict[str, Any]:
    tokens = _matrix(resolved["x"], "x")
    stacked = {key: _matrix(resolved[key], key) for key in _STACKED_KEYS}
    output_projection = _matrix(resolved["w_o"], "w_o")
    model_dimension = len(tokens[0])
    heads = _head_blocks(stacked, model_dimension)
    return {
        "x": tokens,
        "heads": heads,
        "w_o": output_projection,
    }


def _head_blocks(
    stacked: Mapping[str, tuple[tuple[float, ...], ...]],
    model_dimension: int,
) -> tuple[dict[str, tuple[tuple[float, ...], ...]], ...]:
    if model_dimension < 1:
        raise ContractViolation("INVALID_PARAMETER", "n, d, d_k, and d_v must be positive")
    counts = {key: divmod(len(matrix), model_dimension) for key, matrix in stacked.items()}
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
        query = stacked["w_q"][start:stop]
        key = stacked["w_k"][start:stop]
        value = stacked["w_v"][start:stop]
        if key_dimension is None:
            key_dimension = len(query[0])
            value_dimension = len(value[0])
        if len(query[0]) != key_dimension or len(key[0]) != key_dimension or len(value[0]) != value_dimension:
            raise ContractViolation("INVALID_PARAMETER", "head dimensions must agree")
        blocks.append({"w_q": query, "w_k": key, "w_v": value})
    return tuple(blocks)


def _dimensions(parsed: Mapping[str, Any]) -> tuple[int, int, int, int, int, int]:
    tokens = parsed["x"]
    heads = parsed["heads"]
    token_count = len(tokens)
    head_count = len(heads)
    model_dimension = len(tokens[0])
    key_dimension = len(heads[0]["w_q"][0])
    value_dimension = len(heads[0]["w_v"][0])
    if min(token_count, head_count, model_dimension, key_dimension, value_dimension) < 1:
        raise ContractViolation("INVALID_PARAMETER", "n, d, d_k, and d_v must be positive")
    projection = parsed["w_o"]
    if len(projection) != head_count * value_dimension:
        raise ContractViolation("INVALID_PARAMETER", "W_O must have h*d_v rows")
    if len(projection[0]) != model_dimension:
        raise ContractViolation("INVALID_PARAMETER", "W_O must have d columns")
    return (
        token_count,
        head_count,
        model_dimension,
        key_dimension,
        value_dimension,
        head_count * value_dimension,
    )


def _limits(parsed: Mapping[str, Any]) -> None:
    token_count, head_count, model_dimension, key_dimension, value_dimension, width = _dimensions(parsed)
    if max(token_count, model_dimension, key_dimension, value_dimension) > _MAX_DIMENSION:
        raise ContractViolation("INVALID_PARAMETER", "attention dimensions exceed the declared bound")
    if head_count > _MAX_HEADS:
        raise ContractViolation("INVALID_PARAMETER", "head count exceeds the declared bound")
    inputs = _input_elements(parsed)
    intermediate = head_count * token_count * (2 * key_dimension + 3 * value_dimension + 2 * token_count)
    head_work = (
        2 * token_count * model_dimension * key_dimension
        + token_count * model_dimension * value_dimension
        + token_count * token_count * key_dimension
        + token_count * token_count * value_dimension
    )
    work = head_count * head_work + token_count * width * model_dimension
    elements = token_count * width + token_count * model_dimension + head_count
    serialized = elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES
    if inputs > _MAX_INPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "attention inputs exceed the declared element bound")
    if intermediate > _MAX_INTERMEDIATE_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "aggregate attention storage exceeds the declared bound")
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "aggregate attention work exceeds the declared bound")
    if elements > _MAX_OUTPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "aggregate attention output exceeds the declared bound")
    if serialized > _MAX_SERIALIZED_BYTES:
        raise ContractViolation("INVALID_PARAMETER", "serialized attention result exceeds the declared bound")


def _input_elements(parsed: Mapping[str, Any]) -> int:
    total = sum(len(row) for row in parsed["x"]) + sum(len(row) for row in parsed["w_o"])
    for head in parsed["heads"]:
        for key in _STACKED_KEYS:
            total += sum(len(row) for row in head[key])
    return total


def _combine(
    parsed: Mapping[str, Any],
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...], tuple[tuple[int, int, int], ...]]:
    from utm_lab.estimates import causal_attention

    token_count = len(parsed["x"])
    value_dimension = len(parsed["heads"][0]["w_v"][0])
    head_outputs: list[tuple[tuple[float, ...], ...]] = []
    for head in parsed["heads"]:
        _scores, _mask, _weights, output = causal_attention._attend(
            parsed["x"],
            head["w_q"],
            head["w_k"],
            head["w_v"],
        )
        head_outputs.append(output)
    concatenated = tuple(
        tuple(value for output in head_outputs for value in output[row])
        for row in range(token_count)
    )
    projected = np.asarray(concatenated, dtype=np.float64) @ np.asarray(parsed["w_o"], dtype=np.float64)
    if not np.all(np.isfinite(projected)):
        raise ContractViolation("INVALID_PARAMETER", "attention arithmetic is outside the supported domain")
    blocks = tuple(
        (index, index * value_dimension, (index + 1) * value_dimension)
        for index in range(len(head_outputs))
    )
    rows = tuple(tuple(float(item) for item in row) for row in projected.tolist())
    return concatenated, rows, blocks


def _outputs(
    concatenated: Sequence[Sequence[float]],
    output: Sequence[Sequence[float]],
    blocks: Sequence[tuple[int, int, int]],
    token_count: int,
    head_count: int,
    model_dimension: int,
    key_dimension: int,
    value_dimension: int,
) -> tuple[OutputValue, ...]:
    block_rows = tuple(
        (
            _finite_index(head_index),
            _finite_index(start),
            _finite_index(stop),
        )
        for head_index, start, stop in blocks
    )
    return (
        _indexed_table("concatenated_states", "feature_index", "value", concatenated),
        _indexed_table("attention_output", "feature_index", "value", output),
        _table(
            "head_feature_blocks",
            ("head_index", "feature_start", "feature_end"),
            ("int", "int", "int"),
            block_rows,
        ),
        _count("token_count", token_count),
        _count("head_count", head_count),
        _count("model_dimension", model_dimension),
        _count("key_dimension", key_dimension),
        _count("value_dimension", value_dimension),
        _count("concatenated_dimension", head_count * value_dimension),
    )


def _finite_index(value: int) -> ScalarValue:
    return ScalarValue(state="finite", value=value, unit="index")


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
