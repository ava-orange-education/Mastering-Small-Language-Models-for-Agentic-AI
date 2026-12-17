"""Weighted composition of two bias-free LoRA adapters on one base weight.

Each adapter keeps the accepted orientation A [r, d_in] and B [d_out, r].
s_i = c_i * alpha_i / r_i and Delta_i = s_i * (B_i @ A_i). The summed update is
also formed by concatenating the scaled B columns and stacking the A rows.
Both forward paths use the accepted matrix product. The combined factor width
may exceed min(d_in, d_out); the theoretical rank bound is
min(d_in, d_out, r_1 + r_2). Supplied operands stay immutable. Arithmetic is
IEEE-754 binary64.

C07-M08 p. 175 and Chapter 7 section 4 pp. 174-176 are the public references.
Figure 7.5 is illustrative context for that section, pp. 174-176.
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
from utm_lab.contracts.units import WEIGHTED_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count
from utm_lab.estimates.lora_forward_merge import _add, _matmul, _scale, _transpose

_MAX_BATCH = 4
_MAX_D_IN = 4
_MAX_D_OUT = 4
_MAX_RANK = 2
_MAX_COMBINED = 3
_MAX_MAGNITUDE = 8
_MAX_SCALAR = 8.0
_MAX_ELEMENTS = 30
_MAX_INTERMEDIATE = 54
_MAX_WORK = 90
_MAX_SERIAL = 56
_LABEL = "weighted LoRA composition"
_DERIVED_KEYS = (
    "batch_count",
    "d_in",
    "d_out",
    "rank_1",
    "rank_2",
    "combined_width",
    "element_count",
)
_MATRIX_KEYS = ("w0", "inputs", "factor_a1", "factor_b1", "factor_a2", "factor_b2")
_SCALAR_KEYS = ("alpha_1", "coefficient_1", "alpha_2", "coefficient_2")
_RECORDED_ASSUMPTIONS = (
    "Each adapter uses A [r, d_in] and B [d_out, r]. Signed coefficients may be zero.",
    "s_i = c_i*alpha_i/r_i. Delta_i = s_i*(B_i @ A_i). DeltaW = Delta_1 + Delta_2.",
    "B_concat joins scaled B columns. A_stack stacks A rows. Delta_concat = B_concat @ A_stack.",
    "Yunmerged adds both adapter contributions to Ybase. Ymerged uses W0 + DeltaW.",
    "rank_bound = min(d_in, d_out, r_1+r_2). Combined width may exceed that bound.",
    "Arithmetic is IEEE-754 binary64. Comparisons use relative and absolute tolerance 1e-12.",
    (
        "Bounds: batch 4, d_in 4, d_out 4, each rank 2, combined width 3; magnitude 8; "
        "alpha and coefficients through 8, including zero and negative values; "
        "30 input elements; intermediate products 2*d_out*combined*d_in + n*d_in*combined "
        "at most 54; matrix-product work at most 90; serialized cells "
        "6 + 5*d_out*d_in + 5*n*d_out at most 56."
    ),
)


class WeightedLoraResult(BaseModel):
    """Two scaled LoRA updates, both compositions, and both forward paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    w0: tuple[tuple[float, ...], ...]
    inputs: tuple[tuple[float, ...], ...]
    factor_a1: tuple[tuple[float, ...], ...]
    factor_b1: tuple[tuple[float, ...], ...]
    factor_a2: tuple[tuple[float, ...], ...]
    factor_b2: tuple[tuple[float, ...], ...]
    alpha_1: float
    alpha_2: float
    coefficient_1: float
    coefficient_2: float
    rank_1: StrictInt
    rank_2: StrictInt
    scale_1: float
    scale_2: float
    delta_1: tuple[tuple[float, ...], ...]
    delta_2: tuple[tuple[float, ...], ...]
    delta_w: tuple[tuple[float, ...], ...]
    delta_concat: tuple[tuple[float, ...], ...]
    w_merged: tuple[tuple[float, ...], ...]
    y_base: tuple[tuple[float, ...], ...]
    y_adapter_1: tuple[tuple[float, ...], ...]
    y_adapter_2: tuple[tuple[float, ...], ...]
    y_unmerged: tuple[tuple[float, ...], ...]
    y_merged: tuple[tuple[float, ...], ...]
    combined_factor_width: StrictInt
    rank_bound: StrictInt
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_weighted_lora_composition(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate both adapters before any matrix product."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    matrices = {key: _matrix(supplied, key) for key in _MATRIX_KEYS}
    scalars = {key: _scalar(supplied, key) for key in _SCALAR_KEYS}
    w0 = matrices["w0"]
    inputs = matrices["inputs"]
    d_out = len(w0)
    d_in = len(w0[0])
    rank_1 = len(matrices["factor_a1"])
    rank_2 = len(matrices["factor_a2"])
    batch = len(inputs)
    _compatible(w0, inputs, matrices["factor_a1"], matrices["factor_b1"], matrices["factor_a2"], matrices["factor_b2"])
    if rank_1 > min(d_in, d_out) or rank_2 > min(d_in, d_out):
        raise ContractViolation("INVALID_PARAMETER", "an adapter rank is infeasible")
    elements = _bounds(batch, d_in, d_out, rank_1, rank_2)
    _matches(claimed, batch, d_in, d_out, rank_1, rank_2, elements)
    checked = {
        **matrices,
        **scalars,
        "batch_count": batch,
        "d_in": d_in,
        "d_out": d_out,
        "rank_1": rank_1,
        "rank_2": rank_2,
        "combined_width": rank_1 + rank_2,
        "element_count": elements,
    }
    return _checked(experiment, checked)


def estimate_weighted_lora_composition(
    raw: Mapping[str, Any] | None = None,
) -> WeightedLoraResult:
    """Validate a two-adapter request, then compose and forward it."""
    experiment = _descriptor()
    resolved = resolve_weighted_lora_composition(experiment, {} if raw is None else raw)
    return _estimate(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == WEIGHTED_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged weighted LoRA descriptor is missing")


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


def _scalar(supplied: Mapping[str, Any], key: str) -> float:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is bool or type(value) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a float")
    if type(value) is int and abs(value) > _MAX_SCALAR:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds the declared bound")
    number = float(value)
    if not math.isfinite(number):
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects nonfinite values")
    if abs(number) > _MAX_SCALAR:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds the declared bound")
    return number


def _compatible(
    w0: Sequence[Sequence[float]],
    inputs: Sequence[Sequence[float]],
    factor_a1: Sequence[Sequence[float]],
    factor_b1: Sequence[Sequence[float]],
    factor_a2: Sequence[Sequence[float]],
    factor_b2: Sequence[Sequence[float]],
) -> None:
    d_in = len(w0[0])
    d_out = len(w0)
    pairs = ((factor_a1, factor_b1), (factor_a2, factor_b2))
    for factor_a, factor_b in pairs:
        if len(factor_a[0]) != d_in or len(factor_b) != d_out or len(factor_b[0]) != len(factor_a):
            raise ContractViolation("INVALID_PARAMETER", "factor shapes are incompatible")
    if len(inputs[0]) != d_in:
        raise ContractViolation("INVALID_PARAMETER", "inputs width does not match the base weight")


def _bounds(batch: int, d_in: int, d_out: int, rank_1: int, rank_2: int) -> int:
    if batch > _MAX_BATCH:
        raise ContractViolation("INVALID_PARAMETER", "batch count exceeds the declared bound")
    if d_in > _MAX_D_IN:
        raise ContractViolation("INVALID_PARAMETER", "input width exceeds the declared bound")
    if d_out > _MAX_D_OUT:
        raise ContractViolation("INVALID_PARAMETER", "output width exceeds the declared bound")
    if rank_1 > _MAX_RANK or rank_2 > _MAX_RANK:
        raise ContractViolation("INVALID_PARAMETER", "adapter rank exceeds the declared bound")
    combined = rank_1 + rank_2
    if combined > _MAX_COMBINED:
        raise ContractViolation("INVALID_PARAMETER", "combined factor width exceeds the declared bound")
    elements = d_out * d_in + batch * d_in + combined * d_in + d_out * combined
    if elements > _MAX_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "input elements exceed the declared bound")
    intermediate = 2 * d_out * combined * d_in + batch * d_in * combined
    if intermediate > _MAX_INTERMEDIATE:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "intermediate arithmetic exceeds the declared bound",
        )
    work = (
        2 * d_out * combined * d_in
        + 2 * batch * d_in * d_out
        + batch * d_in * combined
        + batch * combined * d_out
    )
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "matrix-product work exceeds the declared bound")
    if 6 + 5 * d_out * d_in + 5 * batch * d_out > _MAX_SERIAL:
        raise ContractViolation("INVALID_PARAMETER", "serialized composition exceeds the declared bound")
    return elements


def _matches(
    claimed: Mapping[str, Any],
    batch: int,
    d_in: int,
    d_out: int,
    rank_1: int,
    rank_2: int,
    elements: int,
) -> None:
    expected = {
        "batch_count": batch,
        "d_in": d_in,
        "d_out": d_out,
        "rank_1": rank_1,
        "rank_2": rank_2,
        "combined_width": rank_1 + rank_2,
        "element_count": elements,
    }
    messages = {
        "batch_count": "batch_count does not match the input rows",
        "d_in": "d_in does not match the base weight",
        "d_out": "d_out does not match the base weight",
        "rank_1": "rank_1 does not match the first factor shapes",
        "rank_2": "rank_2 does not match the second factor shapes",
        "combined_width": "combined_width does not match the factor ranks",
        "element_count": "element_count does not match the supplied inputs",
    }
    for key, value in expected.items():
        if claimed[key] is not None and claimed[key] != value:
            raise ContractViolation("INVALID_PARAMETER", messages[key])


def _estimate(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> WeightedLoraResult:
    w0 = _float_matrix(resolved["w0"])
    inputs = _float_matrix(resolved["inputs"])
    factor_a1 = _float_matrix(resolved["factor_a1"])
    factor_b1 = _float_matrix(resolved["factor_b1"])
    factor_a2 = _float_matrix(resolved["factor_a2"])
    factor_b2 = _float_matrix(resolved["factor_b2"])
    alpha_1 = float(resolved["alpha_1"])
    alpha_2 = float(resolved["alpha_2"])
    coefficient_1 = float(resolved["coefficient_1"])
    coefficient_2 = float(resolved["coefficient_2"])
    rank_1 = len(factor_a1)
    rank_2 = len(factor_a2)
    composed = _compose(
        w0,
        inputs,
        factor_a1,
        factor_b1,
        factor_a2,
        factor_b2,
        alpha_1,
        alpha_2,
        coefficient_1,
        coefficient_2,
        rank_1,
        rank_2,
    )
    d_in = len(w0[0])
    d_out = len(w0)
    combined = rank_1 + rank_2
    rank_bound = min(d_in, d_out, combined)
    return WeightedLoraResult(
        w0=w0,
        inputs=inputs,
        factor_a1=factor_a1,
        factor_b1=factor_b1,
        factor_a2=factor_a2,
        factor_b2=factor_b2,
        alpha_1=alpha_1,
        alpha_2=alpha_2,
        coefficient_1=coefficient_1,
        coefficient_2=coefficient_2,
        rank_1=rank_1,
        rank_2=rank_2,
        scale_1=composed[0],
        scale_2=composed[1],
        delta_1=composed[2],
        delta_2=composed[3],
        delta_w=composed[4],
        delta_concat=composed[5],
        w_merged=composed[6],
        y_base=composed[7],
        y_adapter_1=composed[8],
        y_adapter_2=composed[9],
        y_unmerged=composed[10],
        y_merged=composed[11],
        combined_factor_width=combined,
        rank_bound=rank_bound,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(rank_1, rank_2, combined, rank_bound, composed),
    )


def _float_matrix(value: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(item) for item in row) for row in value)


def _compose(
    w0: Sequence[Sequence[float]],
    inputs: Sequence[Sequence[float]],
    factor_a1: Sequence[Sequence[float]],
    factor_b1: Sequence[Sequence[float]],
    factor_a2: Sequence[Sequence[float]],
    factor_b2: Sequence[Sequence[float]],
    alpha_1: float,
    alpha_2: float,
    coefficient_1: float,
    coefficient_2: float,
    rank_1: int,
    rank_2: int,
) -> tuple[Any, ...]:
    scale_1 = coefficient_1 * alpha_1 / rank_1
    scale_2 = coefficient_2 * alpha_2 / rank_2
    delta_1 = _scale(_matmul(factor_b1, factor_a1), scale_1)
    delta_2 = _scale(_matmul(factor_b2, factor_a2), scale_2)
    delta_w = _add(delta_1, delta_2)
    b_concat = _concat_columns(_scale(factor_b1, scale_1), _scale(factor_b2, scale_2))
    a_stack = tuple(factor_a1) + tuple(factor_a2)
    delta_concat = _matmul(b_concat, a_stack)
    w_merged = _add(w0, delta_w)
    y_base = _matmul(inputs, _transpose(w0))
    y_adapter_1 = _adapter(inputs, factor_a1, factor_b1, scale_1)
    y_adapter_2 = _adapter(inputs, factor_a2, factor_b2, scale_2)
    y_unmerged = _add(_add(y_base, y_adapter_1), y_adapter_2)
    y_merged = _matmul(inputs, _transpose(w_merged))
    values = [scale_1, scale_2]
    matrices = (
        delta_1,
        delta_2,
        delta_w,
        delta_concat,
        w_merged,
        y_base,
        y_adapter_1,
        y_adapter_2,
        y_unmerged,
        y_merged,
    )
    values.extend(item for matrix in matrices for row in matrix for item in row)
    if any(not math.isfinite(item) for item in values):
        raise ContractViolation("INVALID_PARAMETER", "composition arithmetic is not finite")
    return (
        scale_1,
        scale_2,
        delta_1,
        delta_2,
        delta_w,
        delta_concat,
        w_merged,
        y_base,
        y_adapter_1,
        y_adapter_2,
        y_unmerged,
        y_merged,
    )


def _adapter(
    inputs: Sequence[Sequence[float]],
    factor_a: Sequence[Sequence[float]],
    factor_b: Sequence[Sequence[float]],
    scale: float,
) -> tuple[tuple[float, ...], ...]:
    hidden = _matmul(inputs, _transpose(factor_a))
    return _scale(_matmul(hidden, _transpose(factor_b)), scale)


def _concat_columns(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    return tuple(row + extra for row, extra in zip(left, right, strict=True))


def _outputs(
    rank_1: int,
    rank_2: int,
    combined: int,
    rank_bound: int,
    composed: Sequence[Any],
) -> tuple[OutputValue, ...]:
    scale_1, scale_2 = composed[0], composed[1]
    names = (
        "delta_1",
        "delta_2",
        "delta_w",
        "delta_concat",
        "w_merged",
        "y_base",
        "y_adapter_1",
        "y_adapter_2",
        "y_unmerged",
        "y_merged",
    )
    tables = tuple(_matrix_table(name, composed[index + 2]) for index, name in enumerate(names))
    return (
        _value("scale_1", scale_1),
        _value("scale_2", scale_2),
        _count("rank_1", rank_1),
        _count("rank_2", rank_2),
        _count("combined_factor_width", combined),
        _count("rank_bound", rank_bound),
        *tables,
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
