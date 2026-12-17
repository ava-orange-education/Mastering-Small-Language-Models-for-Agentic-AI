"""Tensor, channel, and group symmetric quantization.

All three schemes share the symmetric code range Q = 2**(b-1)-1, zero-point 0,
and the accepted ties-to-even rounding primitive. A positive block scale is
maximum(abs(w))/Q. An all-zero block uses scale 1. Groups stay inside one
output row, and a short tail keeps only its real elements.

Calibration rules are derived. C05-M02, pp. 119-120, and Figure 5.3 are the
public references. Figure 5.3 is qualitative context. Arithmetic is binary64.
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
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import SYMMETRIC_EXPERIMENT_ID
from utm_lab.estimates import scalar_affine_quantization
from utm_lab.estimates.causal_attention import _count, _table

_MAX_ROWS = 4
_MAX_COLS = 4
_MAX_ELEMENTS = 8
_MAX_MAGNITUDE = 8.0
_MAX_GROUP = 4
_MAX_SCALES = 12
_MAX_WORK = 32
_MAX_NORMALIZED = 128.0
_MAX_RECONSTRUCTION = 128.0
_MAX_SQUARED = 50000.0
_MAX_SERIAL = 88
_LABEL = "deterministic symmetric granularity comparison"
_DERIVED_KEYS = ("d_out", "d_in", "element_count")
_SCHEMES = ("tensor", "channel", "group")
_RECORDED_ASSUMPTIONS = (
    "Calibration rules are derived from C05-M02. Figure 5.3 is qualitative context.",
    "Q = 2**(b-1)-1, qmin = -Q, qmax = Q, and the zero-point is 0.",
    "A positive block uses s = max(abs(w))/Q. An all-zero block uses s = 1.",
    "Codes use ties-to-even rounding before clipping. Reconstruction is s*q.",
    "Groups stay inside one output row. A short tail contains only its real elements.",
    "MSE weights every original element equally, including short tail groups.",
    "Scheme codes are 0 tensor, 1 channel, and 2 group. Arithmetic is IEEE-754 binary64.",
    (
        "Bounds: 4 by 4, at most 8 elements; magnitude at most 8; group width at most 4; "
        "scale count 1 + rows + row-groups at most 12; work is elements * bits, at most 32; "
        "|w|/s at most 128; s*Q at most 128; summed squared bounds at most 50000, "
        "with all-zero blocks contributing 0; "
        "serialized elements are 10 * elements + scale count, at most 88."
    ),
)


class ScaleBlock(BaseModel):
    """One half-open calibration block."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scheme: StrictInt
    row_start: StrictInt
    row_end: StrictInt
    col_start: StrictInt
    col_end: StrictInt
    scale: float


class SymmetricGranularityResult(BaseModel):
    """Scales, codes, reconstructions, and element-weighted errors."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weights: tuple[tuple[float, ...], ...]
    bits: StrictInt
    group_width: StrictInt
    code_limit: StrictInt
    blocks: tuple[ScaleBlock, ...]
    tensor_codes: tuple[tuple[int, ...], ...]
    channel_codes: tuple[tuple[int, ...], ...]
    group_codes: tuple[tuple[int, ...], ...]
    tensor_reconstructed: tuple[tuple[float, ...], ...]
    channel_reconstructed: tuple[tuple[float, ...], ...]
    group_reconstructed: tuple[tuple[float, ...], ...]
    tensor_mse: float
    channel_mse: float
    group_mse: float
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_symmetric_granularity(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate dimensions, scales, and arithmetic before rounding."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if "weights" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "weights is required")
    weights = _weights(supplied["weights"])
    supplied["weights"] = weights
    if "bits" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "bits is required")
    bits = _bits(supplied["bits"])
    supplied["bits"] = bits
    if "group_width" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "group_width is required")
    group_width = _group_width(supplied["group_width"])
    supplied["group_width"] = group_width
    d_out = len(weights)
    d_in = len(weights[0])
    _shape_bounds(d_out, d_in, group_width)
    _value_bounds(weights)
    scale_count = _scale_count(d_out, d_in, group_width)
    _resource_bounds(d_out * d_in, bits, scale_count)
    _arithmetic_bounds(weights, bits, group_width)
    if claimed["d_out"] is not None and claimed["d_out"] != d_out:
        raise ContractViolation("INVALID_PARAMETER", "d_out does not match the supplied weights")
    if claimed["d_in"] is not None and claimed["d_in"] != d_in:
        raise ContractViolation("INVALID_PARAMETER", "d_in does not match the supplied weights")
    if claimed["element_count"] is not None and claimed["element_count"] != d_out * d_in:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "element_count does not match the supplied weights",
        )
    resolved = _checked(
        experiment,
        {**supplied, "d_out": d_out, "d_in": d_in, "element_count": d_out * d_in},
    )
    return resolved


def estimate_symmetric_granularity(
    raw: Mapping[str, Any] | None = None,
) -> SymmetricGranularityResult:
    """Validate a matrix, then quantize only the admitted blocks."""
    experiment = _descriptor()
    resolved = resolve_symmetric_granularity(experiment, {} if raw is None else raw)
    return _compare(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == SYMMETRIC_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged symmetric-granularity descriptor is missing")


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


def _weights(value: object) -> tuple[tuple[float, ...], ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "weights rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "weights requires a matrix")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "weights requires a nonempty matrix")
    width: int | None = None
    rows: list[tuple[float, ...]] = []
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", "weights requires a matrix")
        if len(row) == 0:
            raise ContractViolation("INVALID_PARAMETER", "weights requires a nonempty matrix")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", "weights rejects a ragged matrix")
        items: list[float] = []
        for item in row:
            items.append(_finite_weight(item))
        rows.append(tuple(items))
    return tuple(rows)


def _finite_weight(item: object) -> float:
    if type(item) is bool or type(item) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", "weights must be floats")
    if type(item) is int:
        if abs(item) > _MAX_MAGNITUDE:
            raise ContractViolation("INVALID_PARAMETER", "weight magnitude exceeds the declared bound")
        number = float(item)
    else:
        if not math.isfinite(item):
            raise ContractViolation("INVALID_PARAMETER", "weights rejects nonfinite values")
        number = item
    return 0.0 if number == 0.0 else number


def _bits(value: object) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "bits requires an int")
    if value < 2 or value > 8:
        raise ContractViolation("INVALID_PARAMETER", "bit width is outside the inclusive range")
    return value


def _group_width(value: object) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "group_width requires an int")
    if value <= 0:
        raise ContractViolation("INVALID_PARAMETER", "group width must be positive")
    return value


def _shape_bounds(d_out: int, d_in: int, group_width: int) -> None:
    if d_out > _MAX_ROWS:
        raise ContractViolation("INVALID_PARAMETER", "row count exceeds the declared bound")
    if d_in > _MAX_COLS:
        raise ContractViolation("INVALID_PARAMETER", "column count exceeds the declared bound")
    if d_out * d_in > _MAX_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "matrix elements exceed the declared bound")
    if group_width > _MAX_GROUP:
        raise ContractViolation("INVALID_PARAMETER", "group width exceeds the declared bound")


def _value_bounds(weights: Sequence[Sequence[float]]) -> None:
    if any(abs(item) > _MAX_MAGNITUDE for row in weights for item in row):
        raise ContractViolation("INVALID_PARAMETER", "weight magnitude exceeds the declared bound")


def _scale_count(d_out: int, d_in: int, group_width: int) -> int:
    groups = (d_in + group_width - 1) // group_width
    return 1 + d_out + d_out * groups


def _resource_bounds(elements: int, bits: int, scale_count: int) -> None:
    if scale_count > _MAX_SCALES:
        raise ContractViolation("INVALID_PARAMETER", "scale count exceeds the declared bound")
    if elements * bits > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "quantization work exceeds the declared bound")
    if 10 * elements + scale_count > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized quantization exceeds the declared bound",
        )


def _arithmetic_bounds(
    weights: Sequence[Sequence[float]],
    bits: int,
    group_width: int,
) -> None:
    code_limit = _code_limit(bits)
    squared = 0.0
    for scheme in range(3):
        for row_start, row_end, col_start, col_end in _intervals(
            len(weights),
            len(weights[0]),
            group_width,
            scheme,
        ):
            block = [
                weights[row][col]
                for row in range(row_start, row_end)
                for col in range(col_start, col_end)
            ]
            maximum = max(abs(item) for item in block)
            scale = _scale(maximum, code_limit)
            for item in block:
                normalized = abs(item) / scale
                if normalized > _MAX_NORMALIZED or not math.isfinite(normalized):
                    raise ContractViolation(
                        "INVALID_PARAMETER",
                        "normalized value exceeds the declared bound",
                    )
            reconstruction = scale * code_limit
            if reconstruction > _MAX_RECONSTRUCTION or not math.isfinite(reconstruction):
                raise ContractViolation(
                    "INVALID_PARAMETER",
                    "reconstruction exceeds the declared bound",
                )
            if maximum == 0.0:
                continue
            squared += math.fsum((reconstruction + abs(item)) ** 2 for item in block)
            if squared > _MAX_SQUARED or not math.isfinite(squared):
                raise ContractViolation(
                    "INVALID_PARAMETER",
                    "squared-error bound exceeds the declared bound",
                )


def _scale(maximum: float, code_limit: int) -> float:
    if maximum > 0.0:
        scale = maximum / code_limit
    else:
        scale = 1.0
    if not math.isfinite(scale) or scale <= 0.0:
        raise ContractViolation("INVALID_PARAMETER", "scale is not finite and positive")
    return scale


def _code_limit(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def _intervals(
    d_out: int,
    d_in: int,
    group_width: int,
    scheme: int,
) -> tuple[tuple[int, int, int, int], ...]:
    if scheme == 0:
        return ((0, d_out, 0, d_in),)
    if scheme == 1:
        return tuple((row, row + 1, 0, d_in) for row in range(d_out))
    blocks: list[tuple[int, int, int, int]] = []
    for row in range(d_out):
        column = 0
        while column < d_in:
            end = min(column + group_width, d_in)
            blocks.append((row, row + 1, column, end))
            column = end
    return tuple(blocks)


def _compare(
    experiment: ExperimentDescriptor,
    resolved: Mapping[str, Any],
) -> SymmetricGranularityResult:
    weights = tuple(tuple(row) for row in resolved["weights"])
    bits = resolved["bits"]
    group_width = resolved["group_width"]
    code_limit = _code_limit(bits)
    d_out = len(weights)
    d_in = len(weights[0])
    blocks: list[ScaleBlock] = []
    codes = [_blank_ints(d_out, d_in) for _ in range(3)]
    reconstructed = [_blank_floats(d_out, d_in) for _ in range(3)]
    for scheme in range(3):
        for row_start, row_end, col_start, col_end in _intervals(d_out, d_in, group_width, scheme):
            values = [
                weights[row][col]
                for row in range(row_start, row_end)
                for col in range(col_start, col_end)
            ]
            scale = _scale(max(abs(item) for item in values), code_limit)
            blocks.append(
                ScaleBlock(
                    scheme=scheme,
                    row_start=row_start,
                    row_end=row_end,
                    col_start=col_start,
                    col_end=col_end,
                    scale=scale,
                )
            )
            for row in range(row_start, row_end):
                for col in range(col_start, col_end):
                    code = _quantize(weights[row][col], scale, code_limit)
                    codes[scheme][row][col] = code
                    reconstructed[scheme][row][col] = scale * code
    frozen_codes = tuple(tuple(tuple(row) for row in matrix) for matrix in codes)
    frozen_values = tuple(tuple(tuple(row) for row in matrix) for matrix in reconstructed)
    errors = tuple(_mse(weights, matrix) for matrix in frozen_values)
    return SymmetricGranularityResult(
        weights=weights,
        bits=bits,
        group_width=group_width,
        code_limit=code_limit,
        blocks=tuple(blocks),
        tensor_codes=frozen_codes[0],
        channel_codes=frozen_codes[1],
        group_codes=frozen_codes[2],
        tensor_reconstructed=frozen_values[0],
        channel_reconstructed=frozen_values[1],
        group_reconstructed=frozen_values[2],
        tensor_mse=errors[0],
        channel_mse=errors[1],
        group_mse=errors[2],
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(frozen_codes, frozen_values, errors, blocks, code_limit, d_out, d_in),
    )


def _blank_ints(d_out: int, d_in: int) -> list[list[int]]:
    return [[0 for _ in range(d_in)] for _ in range(d_out)]


def _blank_floats(d_out: int, d_in: int) -> list[list[float]]:
    return [[0.0 for _ in range(d_in)] for _ in range(d_out)]


def _quantize(weight: float, scale: float, code_limit: int) -> int:
    raw = scalar_affine_quantization._round_ties_to_even(weight / scale)
    return min(max(raw, -code_limit), code_limit)


def _mse(
    weights: Sequence[Sequence[float]],
    reconstructed: Sequence[Sequence[float]],
) -> float:
    squares = [
        (reconstructed[row][col] - weights[row][col]) ** 2
        for row in range(len(weights))
        for col in range(len(weights[0]))
    ]
    return math.fsum(squares) / len(squares)


def _outputs(
    codes: Sequence[Sequence[Sequence[int]]],
    reconstructed: Sequence[Sequence[Sequence[float]]],
    errors: Sequence[float],
    blocks: Sequence[ScaleBlock],
    code_limit: int,
    d_out: int,
    d_in: int,
) -> tuple[OutputValue, ...]:
    names = ("tensor", "channel", "group")
    outputs: list[OutputValue] = [_boundaries(blocks)]
    for scheme, name in enumerate(names):
        outputs.append(_cells(f"{name}_codes", codes[scheme], "int"))
        outputs.append(_cells(f"{name}_reconstructed", reconstructed[scheme], "finite_float"))
        outputs.append(_finite(f"{name}_mse", errors[scheme]))
        outputs.append(_count(f"{name}_scale_count", sum(block.scheme == scheme for block in blocks)))
    outputs.append(_count("code_limit", code_limit))
    outputs.append(_count("d_out", d_out))
    outputs.append(_count("d_in", d_in))
    return tuple(outputs)


def _boundaries(blocks: Sequence[ScaleBlock]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=block.scheme, unit=None),
            ScalarValue(state="finite", value=block.row_start, unit="index"),
            ScalarValue(state="finite", value=block.row_end, unit="index"),
            ScalarValue(state="finite", value=block.col_start, unit="index"),
            ScalarValue(state="finite", value=block.col_end, unit="index"),
            ScalarValue(state="finite", value=block.scale, unit="value"),
        )
        for block in blocks
    )
    return _table(
        "scale_boundaries",
        ("scheme", "row_start", "row_end", "col_start", "col_end", "scale"),
        ("int", "int", "int", "int", "int", "finite_float"),
        rows,
    )


def _cells(output_id: str, matrix: Sequence[Sequence[int | float]], value_type: str) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=row_index, unit="index"),
            ScalarValue(state="finite", value=col_index, unit="index"),
            ScalarValue(state="finite", value=item, unit=None),
        )
        for row_index, row in enumerate(matrix)
        for col_index, item in enumerate(row)
    )
    return _table(
        output_id,
        ("row_index", "column_index", "value"),
        ("int", "int", value_type),
        rows,
    )


def _finite(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="value"),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
