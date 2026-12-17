"""Analytical KV-cache payload estimate for homogeneous, equal-length sequences.

This module does not register a handler. The composition root owns that binding.
"""

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import CHAPTER1_EXPERIMENT_ID, CHAPTER1_PARAMETER_KEYS

_BYTES_PER_MIB = 1_048_576
_KEYS_AND_VALUES = 2
_LABEL = "analytical KV-cache payload estimate"
_RECORDED_ASSUMPTIONS = (
    "Cached sequences have equal length.",
    "The estimate excludes model weights, activations, padding, metadata, allocator overhead, and runtime workspaces.",
)


class KvCacheEstimate(BaseModel):
    """Scalar payload estimate. Bytes stay exact integers; MiB uses 1,048,576."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kv_cache_bytes: StrictInt
    kv_cache_mib: StrictFloat
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def estimate_kv_cache(raw: Mapping[str, Any] | None = None) -> KvCacheEstimate:
    """Validate raw inputs through the packaged Chapter 1 specs, then estimate."""
    experiment = _chapter1_descriptor()
    supplied = {} if raw is None else raw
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
    payload = _payload_bytes(resolved)
    mebibytes = payload / _BYTES_PER_MIB
    outputs = (
        OutputValue(
            output_id="kv_cache_bytes",
            scalar=ScalarValue(state="finite", value=payload, unit="bytes"),
        ),
        OutputValue(
            output_id="kv_cache_mib",
            scalar=ScalarValue(state="finite", value=mebibytes, unit="MiB"),
        ),
    )
    return KvCacheEstimate(
        kv_cache_bytes=payload,
        kv_cache_mib=mebibytes,
        assumptions=_assumptions(experiment.assumptions),
        outputs=outputs,
    )


def _chapter1_descriptor():
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CHAPTER1_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged Chapter 1 descriptor is missing")


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)


def _payload_bytes(resolved: Mapping[str, Any]) -> int:
    payload = _KEYS_AND_VALUES
    for key in CHAPTER1_PARAMETER_KEYS:
        value = resolved[key]
        if type(value) is not int:
            raise TypeError(f"{key} must be an int after validation")
        payload *= value
    return payload
