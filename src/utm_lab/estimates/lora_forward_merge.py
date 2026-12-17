"""Bias-free LoRA forward and merge equivalence for one layer.

Factor orientation is A [r, d_in] and B [d_out, r]. Rank is inferred from those
shapes. scale = alpha / r, DeltaW = scale * (B @ A), and Wmerged = W0 + DeltaW
is a new matrix. Row batches use Ybase = X @ W0.T and
Yadapter = scale * ((X @ A.T) @ B.T). The unmerged sum and the merged forward
are both returned. dense_count = d_out * d_in and
adapter_count = r * (d_in + d_out). Arithmetic is IEEE-754 binary64.

C07-M01, pp. 165-166, and C07-M02 section 2, pp. 168-173, are the public references.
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
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import LORA_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count

_MAX_BATCH = 4
_MAX_D_IN = 4
_MAX_D_OUT = 4
_MAX_RANK = 2
_MAX_MAGNITUDE = 8
_MAX_ALPHA = 8.0
_MAX_ELEMENTS = 24
_MAX_INTERMEDIATE = 24
_MAX_WORK = 56
_MAX_SERIAL = 32
_LABEL = "LoRA forward and merge equivalence"
_DERIVED_KEYS = ("batch_count", "d_in", "d_out", "rank", "element_count")
_RECORDED_ASSUMPTIONS = (
    "Factor orientation is A [r, d_in] and B [d_out, r]. Rank is inferred from those shapes.",
    "scale = alpha/r. DeltaW = scale*(B @ A). Wmerged = W0 + DeltaW is a separate matrix.",
    "Row batches are bias-free: Ybase = X @ W0.T and Yadapter = scale*((X @ A.T) @ B.T).",
    "Yunmerged = Ybase + Yadapter and Ymerged = X @ Wmerged.T. Both final outputs have shape [n, d_out].",
    "dense_count = d_out*d_in. adapter_count = r*(d_in+d_out). The adapter may contain more scalars.",
    "Arithmetic is IEEE-754 binary64. Comparisons use relative and absolute tolerance 1e-12.",
    (
        "Bounds: batch 4, d_in 4, d_out 4, rank 2; magnitude 8; alpha through 8, including zero; "
        "24 input elements; intermediate products d_out*r*d_in + n*d_in*r at most 24; "
        "matrix-product work at most 56; serialized cells 4 + 2*d_out*d_in + 4*n*d_out at most 32."
    ),
)


class LoraForwardResult(BaseModel):
    """One layer's scaled update, merged weights, and both forward paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    w0: tuple[tuple[float, ...], ...]
    factor_a: tuple[tuple[float, ...], ...]
    factor_b: tuple[tuple[float, ...], ...]
    inputs: tuple[tuple[float, ...], ...]
    alpha: float
    rank: StrictInt
    scale: float
    delta_w: tuple[tuple[float, ...], ...]
    w_merged: tuple[tuple[float, ...], ...]
    y_base: tuple[tuple[float, ...], ...]
    y_adapter: tuple[tuple[float, ...], ...]
    y_unmerged: tuple[tuple[float, ...], ...]
    y_merged: tuple[tuple[float, ...], ...]
    dense_count: StrictInt
    adapter_count: StrictInt
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_lora_forward_merge(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate LoRA factors and inputs before any matrix product."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    w0 = _matrix(supplied, "w0")
    factor_a = _matrix(supplied, "factor_a")
    factor_b = _matrix(supplied, "factor_b")
    inputs = _matrix(supplied, "inputs")
    alpha = _alpha(supplied.get("alpha") if "alpha" in supplied else None, "alpha" in supplied)
    d_out = len(w0)
    d_in = len(w0[0])
    rank = len(factor_a)
    batch = len(inputs)
    _compatible(w0, factor_a, factor_b, inputs)
    if rank > min(d_in, d_out):
        raise ContractViolation("INVALID_PARAMETER", "adapter rank is infeasible")
    elements = _bounds(batch, d_in, d_out, rank)
    _matches(claimed, batch, d_in, d_out, rank, elements)
    return _checked(
        experiment,
        {
            "w0": w0,
            "factor_a": factor_a,
            "factor_b": factor_b,
            "inputs": inputs,
            "alpha": alpha,
            "batch_count": batch,
            "d_in": d_in,
            "d_out": d_out,
            "rank": rank,
            "element_count": elements,
        },
    )


def estimate_lora_forward_merge(raw: Mapping[str, Any] | None = None) -> LoraForwardResult:
    """Validate a LoRA request, then evaluate both forward paths."""
    experiment = _descriptor()
    resolved = resolve_lora_forward_merge(experiment, {} if raw is None else raw)
    return _estimate(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == LORA_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged LoRA descriptor is missing")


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


def _matrix(supplied: Mapping[str, Any], key: str) -> tuple[tuple[float, ...], ...]:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be a nonempty matrix")
    rows: list[tuple[float, ...]] = []
    width: int | None = None
    for row in value:
        parsed = _row(row, key)
        if width is None:
            width = len(parsed)
        elif len(parsed) != width:
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a ragged matrix")
        rows.append(parsed)
    return tuple(rows)


def _row(value: object, key: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a malformed row")
    return tuple(_cell(item, key) for item in value)


def _cell(item: object, key: str) -> float:
    if type(item) is bool or type(item) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", f"{key} contains a non-number")
    if type(item) is int and abs(item) > _MAX_MAGNITUDE:
        raise ContractViolation("INVALID_PARAMETER", f"{key} magnitude exceeds the declared bound")
    number = float(item)
    if not math.isfinite(number):
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects nonfinite values")
    if abs(number) > _MAX_MAGNITUDE:
        raise ContractViolation("INVALID_PARAMETER", f"{key} magnitude exceeds the declared bound")
    return number


def _alpha(value: object, present: bool) -> float:
    if not present:
        raise ContractViolation("INVALID_PARAMETER", "alpha is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "alpha rejects explicit null")
    if type(value) is bool or type(value) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", "alpha requires a float")
    if type(value) is int and abs(value) > _MAX_ALPHA:
        raise ContractViolation("INVALID_PARAMETER", "alpha exceeds the declared bound")
    number = float(value)
    if not math.isfinite(number):
        raise ContractViolation("INVALID_PARAMETER", "alpha rejects nonfinite values")
    if abs(number) > _MAX_ALPHA:
        raise ContractViolation("INVALID_PARAMETER", "alpha exceeds the declared bound")
    return number


def _compatible(
    w0: Sequence[Sequence[float]],
    factor_a: Sequence[Sequence[float]],
    factor_b: Sequence[Sequence[float]],
    inputs: Sequence[Sequence[float]],
) -> None:
    d_in = len(w0[0])
    d_out = len(w0)
    rank = len(factor_a)
    if len(factor_a[0]) != d_in or len(factor_b) != d_out or len(factor_b[0]) != rank:
        raise ContractViolation("INVALID_PARAMETER", "factor shapes are incompatible")
    if len(inputs[0]) != d_in:
        raise ContractViolation("INVALID_PARAMETER", "inputs width does not match the base weight")


def _bounds(batch: int, d_in: int, d_out: int, rank: int) -> int:
    if batch > _MAX_BATCH:
        raise ContractViolation("INVALID_PARAMETER", "batch count exceeds the declared bound")
    if d_in > _MAX_D_IN:
        raise ContractViolation("INVALID_PARAMETER", "input width exceeds the declared bound")
    if d_out > _MAX_D_OUT:
        raise ContractViolation("INVALID_PARAMETER", "output width exceeds the declared bound")
    if rank > _MAX_RANK:
        raise ContractViolation("INVALID_PARAMETER", "adapter rank exceeds the declared bound")
    elements = d_out * d_in + rank * d_in + d_out * rank + batch * d_in
    if elements > _MAX_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "input elements exceed the declared bound")
    intermediate = d_out * rank * d_in + batch * d_in * rank
    if intermediate > _MAX_INTERMEDIATE:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "intermediate arithmetic exceeds the declared bound",
        )
    work = (
        d_out * rank * d_in
        + 2 * batch * d_in * d_out
        + batch * d_in * rank
        + batch * rank * d_out
    )
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "matrix-product work exceeds the declared bound")
    if 4 + 2 * d_out * d_in + 4 * batch * d_out > _MAX_SERIAL:
        raise ContractViolation("INVALID_PARAMETER", "serialized LoRA exceeds the declared bound")
    return elements


def _matches(
    claimed: Mapping[str, Any],
    batch: int,
    d_in: int,
    d_out: int,
    rank: int,
    elements: int,
) -> None:
    expected = {
        "batch_count": batch,
        "d_in": d_in,
        "d_out": d_out,
        "rank": rank,
        "element_count": elements,
    }
    messages = {
        "batch_count": "batch_count does not match the input rows",
        "d_in": "d_in does not match the base weight",
        "d_out": "d_out does not match the base weight",
        "rank": "rank does not match the factor shapes",
        "element_count": "element_count does not match the supplied inputs",
    }
    for key, value in expected.items():
        if claimed[key] is not None and claimed[key] != value:
            raise ContractViolation("INVALID_PARAMETER", messages[key])


def _estimate(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> LoraForwardResult:
    w0 = tuple(tuple(float(item) for item in row) for row in resolved["w0"])
    factor_a = tuple(tuple(float(item) for item in row) for row in resolved["factor_a"])
    factor_b = tuple(tuple(float(item) for item in row) for row in resolved["factor_b"])
    inputs = tuple(tuple(float(item) for item in row) for row in resolved["inputs"])
    alpha = float(resolved["alpha"])
    rank = len(factor_a)
    d_in = len(w0[0])
    d_out = len(w0)
    scale, delta_w, w_merged, y_base, y_adapter, y_unmerged, y_merged = _forward(
        w0,
        factor_a,
        factor_b,
        inputs,
        alpha,
        rank,
    )
    dense_count = d_out * d_in
    adapter_count = rank * (d_in + d_out)
    return LoraForwardResult(
        w0=w0,
        factor_a=factor_a,
        factor_b=factor_b,
        inputs=inputs,
        alpha=alpha,
        rank=rank,
        scale=scale,
        delta_w=delta_w,
        w_merged=w_merged,
        y_base=y_base,
        y_adapter=y_adapter,
        y_unmerged=y_unmerged,
        y_merged=y_merged,
        dense_count=dense_count,
        adapter_count=adapter_count,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            rank,
            scale,
            dense_count,
            adapter_count,
            delta_w,
            w_merged,
            y_base,
            y_adapter,
            y_unmerged,
            y_merged,
        ),
    )


def _forward(
    w0: Sequence[Sequence[float]],
    factor_a: Sequence[Sequence[float]],
    factor_b: Sequence[Sequence[float]],
    inputs: Sequence[Sequence[float]],
    alpha: float,
    rank: int,
) -> tuple[
    float,
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
]:
    scale = alpha / rank
    delta_w = _scale(_matmul(factor_b, factor_a), scale)
    w_merged = _add(w0, delta_w)
    y_base = _matmul(inputs, _transpose(w0))
    hidden = _matmul(inputs, _transpose(factor_a))
    y_adapter = _scale(_matmul(hidden, _transpose(factor_b)), scale)
    y_unmerged = _add(y_base, y_adapter)
    y_merged = _matmul(inputs, _transpose(w_merged))
    matrices = (delta_w, w_merged, y_base, y_adapter, y_unmerged, y_merged)
    values = [scale]
    values.extend(value for matrix in matrices for row in matrix for value in row)
    _require_finite(values)
    return scale, delta_w, w_merged, y_base, y_adapter, y_unmerged, y_merged


def _matmul(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    width = len(right[0])
    shared = len(right)
    product = tuple(
        tuple(math.fsum(row[index] * right[index][column] for index in range(shared)) for column in range(width))
        for row in left
    )
    if any(not math.isfinite(value) for row in product for value in row):
        raise ContractViolation("INVALID_PARAMETER", "matrix-product arithmetic is not finite")
    return product


def _transpose(matrix: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(row[column] for row in matrix) for column in range(len(matrix[0])))


def _scale(matrix: Sequence[Sequence[float]], scale: float) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(scale * value for value in row) for row in matrix)


def _add(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(item + other for item, other in zip(row, extra, strict=True))
        for row, extra in zip(left, right, strict=True)
    )


def _require_finite(values: Sequence[float]) -> None:
    if any(not math.isfinite(value) for value in values):
        raise ContractViolation("INVALID_PARAMETER", "LoRA arithmetic is not finite")


def _outputs(
    rank: int,
    scale: float,
    dense_count: int,
    adapter_count: int,
    delta_w: Sequence[Sequence[float]],
    w_merged: Sequence[Sequence[float]],
    y_base: Sequence[Sequence[float]],
    y_adapter: Sequence[Sequence[float]],
    y_unmerged: Sequence[Sequence[float]],
    y_merged: Sequence[Sequence[float]],
) -> tuple[OutputValue, ...]:
    return (
        _count("rank", rank),
        _value("scale", scale),
        _count("dense_count", dense_count),
        _count("adapter_count", adapter_count),
        _matrix_table("delta_w", delta_w),
        _matrix_table("w_merged", w_merged),
        _matrix_table("y_base", y_base),
        _matrix_table("y_adapter", y_adapter),
        _matrix_table("y_unmerged", y_unmerged),
        _matrix_table("y_merged", y_merged),
    )


def _value(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="value"),
    )


def _matrix_table(output_id: str, matrix: Sequence[Sequence[float]]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=row_index, unit="index"),
            ScalarValue(state="finite", value=column_index, unit="index"),
            ScalarValue(state="finite", value=float(item), unit="value"),
        )
        for row_index, row in enumerate(matrix)
        for column_index, item in enumerate(row)
    )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=("row", "column", "value"),
            columns=(
                ColumnSpec(column_id="row", value_type="int", unit=None),
                ColumnSpec(column_id="column", value_type="int", unit=None),
                ColumnSpec(column_id="value", value_type="finite_float", unit=None),
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=64,
        ),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
