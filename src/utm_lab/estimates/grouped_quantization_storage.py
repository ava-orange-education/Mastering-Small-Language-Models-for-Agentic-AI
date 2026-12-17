"""Analytical byte estimate for grouped quantization storage.

Groups are contiguous columns inside one row. Both layouts start every group
on a byte boundary. The short-tail layout stores only the real tail. The
padded-tail layout reserves a full group and counts the unused code slots
separately from bits added by byte rounding.

Both layouts are derived conventions. C05-M02, pp. 119-120, and C05-M03,
pp. 120-122, are the public references. Byte counts use exact integer
arithmetic. Ratios are binary64.
"""

import math
from collections.abc import Mapping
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
from utm_lab.contracts.units import STORAGE_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count

_MAX_ROWS = 4
_MAX_COLS = 8
_MAX_GROUP = 8
_MAX_SCALE = 4
_MAX_ZERO = 4
_MAX_BASELINE = 4
_MAX_WEIGHTS = 16
_MAX_GROUPS = 12
_MAX_ARITHMETIC = 192
_MAX_SERIAL = 160
_MAX_RATIO = 8.0
_LABEL = "analytical grouped quantization storage estimate"
_DERIVED_KEYS = ("weights", "group_count")
_RECORDED_ASSUMPTIONS = (
    "Both byte-aligned storage layouts are derived conventions.",
    "Groups are contiguous columns inside one row and never cross a row.",
    "ceil_bytes(bits) = (bits + 7) // 8. Every group starts on a byte boundary.",
    "The short-tail layout stores only the real tail and has no padded code slots.",
    "The padded-tail layout reserves full groups. Padded slots are not rounding bits.",
    "Metadata is group_count * (scale_bytes + zero_point_bytes). Zero-point bytes may be 0.",
    "Signed savings are baseline bytes minus total bytes and may be negative.",
    "Outputs are analytical estimates. Ratios are IEEE-754 binary64.",
    (
        "Bounds: 4 rows, 8 columns, group width 8, scale and zero-point and baseline "
        "bytes 4; 16 weights; 12 groups; arithmetic products at most 192; "
        "serialized bytes are baseline + both totals, at most 160; each ratio at most 8."
    ),
)


class StorageLayout(BaseModel):
    """One analytical byte layout."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    padded_code_slots: StrictInt
    payload_bytes: StrictInt
    metadata_bytes: StrictInt
    total_bytes: StrictInt
    signed_byte_savings: StrictInt
    baseline_to_estimate_ratio: float


class GroupedStorageResult(BaseModel):
    """Closed-form grouped storage estimate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: StrictInt
    cols: StrictInt
    group_width: StrictInt
    bits: StrictInt
    scale_bytes: StrictInt
    zero_point_bytes: StrictInt
    baseline_bytes_per_weight: StrictInt
    weight_count: StrictInt
    groups_per_row: StrictInt
    group_count: StrictInt
    ideal_payload_bytes: StrictInt
    baseline_bytes: StrictInt
    short_tail: StorageLayout
    padded_tail: StorageLayout
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_grouped_quantization_storage(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate dimensions and byte bounds before any layout is returned."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    rows = _required_int(supplied, "rows", positive=True)
    cols = _required_int(supplied, "cols", positive=True)
    group_width = _required_int(supplied, "group_width", positive=True, label="group width")
    bits = _bits(supplied)
    scale_bytes = _required_int(supplied, "scale_bytes", positive=True, label="scale bytes")
    zero_point_bytes = _required_int(
        supplied,
        "zero_point_bytes",
        positive=False,
        label="zero-point bytes",
    )
    baseline_unit = _required_int(
        supplied,
        "baseline_bytes_per_weight",
        positive=True,
        label="baseline bytes",
    )
    account = _account(rows, cols, group_width, bits, scale_bytes, zero_point_bytes, baseline_unit)
    _bounds(account)
    if claimed["weights"] is not None and claimed["weights"] != account["weight_count"]:
        raise ContractViolation("INVALID_PARAMETER", "weights does not match the supplied dimensions")
    if claimed["group_count"] is not None and claimed["group_count"] != account["group_count"]:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "group_count does not match the supplied dimensions",
        )
    return _checked(
        experiment,
        {
            **supplied,
            "weights": account["weight_count"],
            "group_count": account["group_count"],
        },
    )


def estimate_grouped_quantization_storage(
    raw: Mapping[str, Any] | None = None,
) -> GroupedStorageResult:
    """Validate a storage request, then return the closed-form estimate."""
    experiment = _descriptor()
    resolved = resolve_grouped_quantization_storage(experiment, {} if raw is None else raw)
    return _estimate(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == STORAGE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged grouped-storage descriptor is missing")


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


def _required_int(
    supplied: dict[str, Any],
    key: str,
    *,
    positive: bool,
    label: str | None = None,
) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    name = key if label is None else label
    if positive and value <= 0:
        raise ContractViolation("INVALID_PARAMETER", f"{name} must be positive")
    if not positive and value < 0:
        raise ContractViolation("INVALID_PARAMETER", f"{name} must be nonnegative")
    return value


def _bits(supplied: dict[str, Any]) -> int:
    if "bits" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "bits is required")
    value = supplied["bits"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "bits rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "bits requires an int")
    if value < 2 or value > 8:
        raise ContractViolation("INVALID_PARAMETER", "bit width is outside the inclusive range")
    return value


def _ceil_bytes(bits: int) -> int:
    return (bits + 7) // 8


def _account(
    rows: int,
    cols: int,
    group_width: int,
    bits: int,
    scale_bytes: int,
    zero_point_bytes: int,
    baseline_unit: int,
) -> dict[str, int]:
    weights = rows * cols
    full_groups, tail = divmod(cols, group_width)
    groups_per_row = full_groups + int(tail > 0)
    group_count = rows * groups_per_row
    metadata = group_count * (scale_bytes + zero_point_bytes)
    baseline = weights * baseline_unit
    short_payload = rows * (
        full_groups * _ceil_bytes(group_width * bits)
        + (_ceil_bytes(tail * bits) if tail > 0 else 0)
    )
    padded_payload = group_count * _ceil_bytes(group_width * bits)
    short_total = short_payload + metadata
    padded_total = padded_payload + metadata
    return {
        "rows": rows,
        "cols": cols,
        "group_width": group_width,
        "bits": bits,
        "scale_bytes": scale_bytes,
        "zero_point_bytes": zero_point_bytes,
        "baseline_unit": baseline_unit,
        "weight_count": weights,
        "groups_per_row": groups_per_row,
        "group_count": group_count,
        "ideal_payload_bytes": _ceil_bytes(weights * bits),
        "baseline_bytes": baseline,
        "short_slots": 0,
        "short_payload": short_payload,
        "padded_slots": group_count * group_width - weights,
        "padded_payload": padded_payload,
        "metadata": metadata,
        "short_total": short_total,
        "padded_total": padded_total,
        "short_savings": baseline - short_total,
        "padded_savings": baseline - padded_total,
        "arithmetic": max(
            weights * bits,
            group_count * group_width * bits,
            metadata,
            baseline,
        ),
        "serial": baseline + short_total + padded_total,
    }


def _bounds(account: Mapping[str, int]) -> None:
    if account["rows"] > _MAX_ROWS:
        raise ContractViolation("INVALID_PARAMETER", "row count exceeds the declared bound")
    if account["cols"] > _MAX_COLS:
        raise ContractViolation("INVALID_PARAMETER", "column count exceeds the declared bound")
    if account["group_width"] > _MAX_GROUP:
        raise ContractViolation("INVALID_PARAMETER", "group width exceeds the declared bound")
    if account["scale_bytes"] > _MAX_SCALE:
        raise ContractViolation("INVALID_PARAMETER", "scale bytes exceed the declared bound")
    if account["zero_point_bytes"] > _MAX_ZERO:
        raise ContractViolation("INVALID_PARAMETER", "zero-point bytes exceed the declared bound")
    if account["baseline_unit"] > _MAX_BASELINE:
        raise ContractViolation("INVALID_PARAMETER", "baseline bytes exceed the declared bound")
    if account["weight_count"] > _MAX_WEIGHTS:
        raise ContractViolation("INVALID_PARAMETER", "logical weights exceed the declared bound")
    if account["group_count"] > _MAX_GROUPS:
        raise ContractViolation("INVALID_PARAMETER", "group count exceeds the declared bound")
    if account["arithmetic"] > _MAX_ARITHMETIC:
        raise ContractViolation("INVALID_PARAMETER", "arithmetic magnitude exceeds the declared bound")
    if account["serial"] > _MAX_SERIAL:
        raise ContractViolation("INVALID_PARAMETER", "serialized storage exceeds the declared bound")
    short_ratio = _ratio(account["baseline_bytes"], account["short_total"])
    padded_ratio = _ratio(account["baseline_bytes"], account["padded_total"])
    if (
        short_ratio > _MAX_RATIO
        or padded_ratio > _MAX_RATIO
        or not math.isfinite(short_ratio)
        or not math.isfinite(padded_ratio)
    ):
        raise ContractViolation("INVALID_PARAMETER", "ratio exceeds the declared bound")


def _ratio(baseline: float, total: float) -> float:
    if total <= 0:
        return math.inf
    return float(baseline) / float(total)


def _estimate(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> GroupedStorageResult:
    account = _account(
        resolved["rows"],
        resolved["cols"],
        resolved["group_width"],
        resolved["bits"],
        resolved["scale_bytes"],
        resolved["zero_point_bytes"],
        resolved["baseline_bytes_per_weight"],
    )
    short = _layout(account, "short")
    padded = _layout(account, "padded")
    return GroupedStorageResult(
        rows=resolved["rows"],
        cols=resolved["cols"],
        group_width=resolved["group_width"],
        bits=resolved["bits"],
        scale_bytes=resolved["scale_bytes"],
        zero_point_bytes=resolved["zero_point_bytes"],
        baseline_bytes_per_weight=resolved["baseline_bytes_per_weight"],
        weight_count=int(account["weight_count"]),
        groups_per_row=int(account["groups_per_row"]),
        group_count=int(account["group_count"]),
        ideal_payload_bytes=int(account["ideal_payload_bytes"]),
        baseline_bytes=int(account["baseline_bytes"]),
        short_tail=short,
        padded_tail=padded,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(account, short, padded),
    )


def _layout(account: Mapping[str, int], kind: str) -> StorageLayout:
    prefix = "short" if kind == "short" else "padded"
    total = int(account[f"{prefix}_total"])
    baseline = int(account["baseline_bytes"])
    return StorageLayout(
        padded_code_slots=int(account[f"{prefix}_slots"]),
        payload_bytes=int(account[f"{prefix}_payload"]),
        metadata_bytes=int(account["metadata"]),
        total_bytes=total,
        signed_byte_savings=int(account[f"{prefix}_savings"]),
        baseline_to_estimate_ratio=_ratio(baseline, total),
    )


def _outputs(
    account: Mapping[str, int],
    short: StorageLayout,
    padded: StorageLayout,
) -> tuple[OutputValue, ...]:
    return (
        _count("weight_count", int(account["weight_count"])),
        _count("groups_per_row", int(account["groups_per_row"])),
        _count("group_count", int(account["group_count"])),
        _count("ideal_payload_bytes", int(account["ideal_payload_bytes"])),
        _count("baseline_bytes", int(account["baseline_bytes"])),
        *_layout_outputs("short", short),
        *_layout_outputs("padded", padded),
    )


def _layout_outputs(prefix: str, layout: StorageLayout) -> tuple[OutputValue, ...]:
    return (
        _count(f"{prefix}_padded_code_slots", layout.padded_code_slots),
        _count(f"{prefix}_payload_bytes", layout.payload_bytes),
        _count(f"{prefix}_metadata_bytes", layout.metadata_bytes),
        _count(f"{prefix}_total_bytes", layout.total_bytes),
        _count(f"{prefix}_signed_byte_savings", layout.signed_byte_savings),
        _finite(f"{prefix}_baseline_to_estimate_ratio", layout.baseline_to_estimate_ratio),
    )


def _finite(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="ratio"),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
