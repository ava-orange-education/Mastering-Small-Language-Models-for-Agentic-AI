"""Analytical resident-weight and memory-budget estimate.

Byte arithmetic uses integers and exact rationals. GB and GiB values are display
conversions and are not inputs to that arithmetic. This module does not register
a handler. The composition root owns that binding.

overhead_percent is bounded decimal text: up to 12 digits, an optional fraction
of up to 6 digits, and no exponent or sign. It is parsed exactly.
"""

import re
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import WEIGHT_EXPERIMENT_ID

_BYTES_PER_GB = 1_000_000_000
_BYTES_PER_GIB = 1_073_741_824
_PERCENT = re.compile(r"^(?:0|[1-9][0-9]{0,11})(?:\.[0-9]{1,6})?$")
_REPRESENTATIONS = ("none", "percent", "bytes")
_LABEL = "analytical resident-weight and memory-budget estimate"
_RECORDED_ASSUMPTIONS = (
    "A percentage overhead is raw_weight_bytes times the percentage divided by 100.",
    "KV-cache bytes and runtime bytes are caller-supplied scenario values.",
    "The estimate is not a measured allocation or a peak runtime memory measurement.",
    "GB is 1000000000 bytes and GiB is 1073741824 bytes. Display conversions do not enter the byte arithmetic.",
    "Zero signed headroom is an exact fit, and a negative value is over budget.",
)


class WeightMemoryEstimate(BaseModel):
    """Exact byte quantities plus labeled GB and GiB display conversions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw_weight_bytes: StrictInt
    weight_overhead_bytes: StrictInt
    adjusted_weight_bytes: StrictInt
    total_bytes: StrictInt
    signed_headroom_bytes: StrictInt
    total_gb: StrictFloat
    total_gib: StrictFloat
    overhead_representation: Literal["none", "percent", "bytes"]
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_weight_request(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one weight-budget request and reject it before a result exists."""
    supplied = dict(raw)
    claimed = supplied.pop("overhead_representation", None)
    if "overhead_representation" in raw and claimed not in _REPRESENTATIONS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "overhead representation is not an allowed value",
        )
    resolved = resolve_parameters(
        experiment.parameter_specs,
        supplied,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )
    resolved = validate_resolved_parameters(
        experiment.parameter_specs,
        resolved,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )
    _quantities(resolved)
    representation = _representation(resolved)
    if "overhead_representation" in raw and claimed != representation:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "overhead representation does not match the supplied overhead",
        )
    resolved["overhead_representation"] = representation
    return validate_resolved_parameters(
        experiment.parameter_specs,
        resolved,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )


def estimate_weight_memory(raw: Mapping[str, Any] | None = None) -> WeightMemoryEstimate:
    """Validate raw or already resolved inputs, then estimate."""
    experiment = _descriptor()
    resolved = resolve_weight_request(experiment, {} if raw is None else raw)
    raw_bytes, overhead_bytes, _adjusted, total_bytes, headroom = _quantities(resolved)
    total_gb = total_bytes / _BYTES_PER_GB
    total_gib = total_bytes / _BYTES_PER_GIB
    representation = _representation(resolved)
    outputs = (
        _bytes("raw_weight_bytes", raw_bytes),
        _bytes("weight_overhead_bytes", overhead_bytes),
        _bytes("adjusted_weight_bytes", raw_bytes + overhead_bytes),
        _bytes("total_bytes", total_bytes),
        _bytes("signed_headroom_bytes", headroom),
        _display("total_gb", total_gb, "GB"),
        _display("total_gib", total_gib, "GiB"),
    )
    return WeightMemoryEstimate(
        raw_weight_bytes=raw_bytes,
        weight_overhead_bytes=overhead_bytes,
        adjusted_weight_bytes=raw_bytes + overhead_bytes,
        total_bytes=total_bytes,
        signed_headroom_bytes=headroom,
        total_gb=total_gb,
        total_gib=total_gib,
        overhead_representation=representation,  # type: ignore[arg-type]
        assumptions=_assumptions(experiment.assumptions),
        outputs=outputs,
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == WEIGHT_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged weight and memory-budget descriptor is missing")


def _representation(resolved: Mapping[str, Any]) -> str:
    has_percent = "overhead_percent" in resolved
    has_bytes = "weight_overhead_bytes" in resolved
    if has_percent and has_bytes:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "overhead percentage and overhead bytes are mutually exclusive",
        )
    if has_bytes:
        return "bytes"
    if has_percent:
        return "percent"
    return "none"


def _quantities(resolved: Mapping[str, Any]) -> tuple[int, int, int, int, int]:
    _representation(resolved)
    count = resolved["resident_parameter_count"]
    bits = resolved["bits_per_parameter"]
    kv_cache = resolved["kv_cache_bytes"]
    runtime = resolved["runtime_bytes"]
    budget = resolved["usable_budget_bytes"]
    for key, value in (
        ("resident_parameter_count", count),
        ("bits_per_parameter", bits),
        ("kv_cache_bytes", kv_cache),
        ("runtime_bytes", runtime),
        ("usable_budget_bytes", budget),
    ):
        if type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    product = count * bits
    if product % 8 != 0:
        raise ContractViolation("INVALID_PARAMETER", "raw weight bytes must be an integer")
    raw_bytes = product // 8
    if "weight_overhead_bytes" in resolved:
        overhead_bytes = resolved["weight_overhead_bytes"]
        if type(overhead_bytes) is not int:
            raise ContractViolation("INVALID_PARAMETER", "weight_overhead_bytes requires an int")
    elif "overhead_percent" in resolved:
        overhead_bytes = _percent_overhead(raw_bytes, resolved["overhead_percent"])
    else:
        overhead_bytes = 0
    adjusted = raw_bytes + overhead_bytes
    total = adjusted + kv_cache + runtime
    return raw_bytes, overhead_bytes, adjusted, total, budget - total


def _percent_overhead(raw_bytes: int, text: object) -> int:
    if type(text) is not str or _PERCENT.fullmatch(text) is None:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "overhead percentage must be a bounded decimal",
        )
    overhead = raw_bytes * Fraction(text) / 100
    if overhead.denominator != 1:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "percentage overhead bytes must be an integer",
        )
    return overhead.numerator


def _bytes(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="bytes"),
    )


def _display(output_id: str, value: float, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
