"""Analytical comparison of MHA, uniform GQA, and windowed GQA payloads.

Payload bytes use the K/V factor 2. Pair counts are exact integers per
sequence, layer, and query head. This module does not allocate tensors,
caches, masks, or pair lists, and it does not use the KV-cache estimator cap.
"""

from collections.abc import Mapping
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
from utm_lab.contracts.units import GQA_EXPERIMENT_ID

_KEYS_AND_VALUES = 2
_BYTES_PER_MIB = 1_048_576
_MAX_FACTOR = 1_000_000
_MAX_SEQUENCE = 65_536
_PAYLOAD_PRODUCT_CAP = 16_777_216
_LABEL = "analytical GQA and sliding-window comparison"
_INTEGER_KEYS = (
    "batch",
    "layers",
    "query_heads",
    "kv_heads",
    "head_dim",
    "bytes_per_element",
    "sequence_length",
    "window_size",
)
_RECORDED_ASSUMPTIONS = (
    "The factor 2 counts keys and values.",
    "Full-context MHA retains n tokens and uses query_heads. Its causal pairs are dense.",
    "Full-context uniform GQA retains n tokens and uses kv_heads. Grouping does not change the dense pair count.",
    "Windowed GQA retains min(n, w) tokens, uses kv_heads, and assumes ideal eviction of tokens outside the window.",
    "The causal window includes the current token.",
    "Pair counts are per sequence, per layer, and per query head. They are not multiplied by batch, layers, or head counts.",
    "These are analytical payload and pair estimates, not measured latency, hardware utilization, or allocator memory.",
    (
        "Each scenario payload product, before the K/V multiplier, must be at most "
        f"{_PAYLOAD_PRODUCT_CAP}. Sequence length must be at most {_MAX_SEQUENCE}. "
        "This cap is separate from the KV-cache estimator cap."
    ),
)


class AttentionScenario(BaseModel):
    """One labeled analytical payload and its causal pair count."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: StrictStr
    payload_bytes: StrictInt
    payload_mib: StrictFloat
    causal_pairs: StrictInt


class GqaSwaEstimate(BaseModel):
    """Three analytical attention scenarios for one frozen input set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    full_mha: AttentionScenario
    full_gqa: AttentionScenario
    windowed_gqa: AttentionScenario
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_gqa_swa(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one comparison request before any output record is created."""
    resolved = resolve_parameters(
        experiment.parameter_specs,
        raw,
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
    values = _inputs(resolved)
    _scenarios(values)
    return resolved


def estimate_gqa_swa(raw: Mapping[str, Any] | None = None) -> GqaSwaEstimate:
    """Validate raw or already resolved inputs, then compare the three scenarios."""
    experiment = _descriptor()
    resolved = resolve_gqa_swa(experiment, {} if raw is None else raw)
    full_mha, full_gqa, windowed = _scenarios(_inputs(resolved))
    outputs = (
        *_scenario_outputs("full_mha", full_mha),
        *_scenario_outputs("full_gqa", full_gqa),
        *_scenario_outputs("windowed_gqa", windowed),
    )
    return GqaSwaEstimate(
        full_mha=full_mha,
        full_gqa=full_gqa,
        windowed_gqa=windowed,
        assumptions=_assumptions(experiment.assumptions),
        outputs=outputs,
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == GQA_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged GQA comparison descriptor is missing")


def _inputs(resolved: Mapping[str, Any]) -> dict[str, int]:
    values: dict[str, int] = {}
    for key in _INTEGER_KEYS:
        value = resolved[key]
        if type(value) is not int or value < 1:
            raise ContractViolation("INVALID_PARAMETER", f"{key} must be a strict positive integer")
        ceiling = _MAX_SEQUENCE if key == "sequence_length" else _MAX_FACTOR
        if value > ceiling:
            raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the supported domain")
        values[key] = value
    query_heads = values["query_heads"]
    kv_heads = values["kv_heads"]
    if kv_heads > query_heads or query_heads % kv_heads != 0:
        raise ContractViolation("INVALID_PARAMETER", "kv_heads must evenly divide query_heads")
    return values


def _scenarios(values: dict[str, int]) -> tuple[AttentionScenario, AttentionScenario, AttentionScenario]:
    sequence = values["sequence_length"]
    window = values["window_size"]
    retained = min(window, sequence)
    dense = sequence * (sequence + 1) // 2
    sliding = sequence * retained - retained * (retained - 1) // 2
    full_mha = _scenario(
        "full_mha",
        values,
        retained_tokens=sequence,
        scenario_kv_heads=values["query_heads"],
        pairs=dense,
    )
    full_gqa = _scenario(
        "full_gqa",
        values,
        retained_tokens=sequence,
        scenario_kv_heads=values["kv_heads"],
        pairs=dense,
    )
    windowed = _scenario(
        "windowed_gqa",
        values,
        retained_tokens=retained,
        scenario_kv_heads=values["kv_heads"],
        pairs=sliding,
    )
    return full_mha, full_gqa, windowed


def _scenario(
    scenario_id: str,
    values: dict[str, int],
    *,
    retained_tokens: int,
    scenario_kv_heads: int,
    pairs: int,
) -> AttentionScenario:
    product = _payload_product(
        (
            values["batch"],
            values["layers"],
            retained_tokens,
            scenario_kv_heads,
            values["head_dim"],
            values["bytes_per_element"],
        )
    )
    payload = _KEYS_AND_VALUES * product
    return AttentionScenario(
        scenario_id=scenario_id,
        payload_bytes=payload,
        payload_mib=payload / _BYTES_PER_MIB,
        causal_pairs=pairs,
    )


def _payload_product(factors: tuple[int, ...]) -> int:
    product = 1
    for factor in factors:
        product *= factor
        if product > _PAYLOAD_PRODUCT_CAP:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "payload product exceeds the declared comparison cap",
            )
    return product


def _scenario_outputs(prefix: str, scenario: AttentionScenario) -> tuple[OutputValue, ...]:
    return (
        _output(f"{prefix}_payload_bytes", scenario.payload_bytes, "bytes"),
        _output(f"{prefix}_payload_mib", scenario.payload_mib, "MiB"),
        _output(f"{prefix}_causal_pairs", scenario.causal_pairs, "pairs"),
    )


def _output(output_id: str, value: float, unit: str) -> OutputValue:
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
