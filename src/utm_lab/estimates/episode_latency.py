"""Analytical sequential episode latency. Groups do not overlap.

Each group duration is multiplied by its repeat count. Repeated steps are not
expanded. Totals use milliseconds and IEEE-754 binary64. Positive comparisons
use relative tolerance 1e-12 and absolute tolerance 0.
"""

import math
import sys
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import LATENCY_EXPERIMENT_ID

_MAX_GROUPS = 32
_MAX_REPEAT = 10**9
_MAX_TOTAL_MS = 1e15
_FLOAT_MAX = sys.float_info.max
_CATEGORIES = ("inference_ms", "tool_use_ms", "retrieval_ms", "other_ms")
_OUTPUTS = (
    ("cumulative_inference_ms", "Cumulative inference time."),
    ("cumulative_tool_ms", "Cumulative tool time."),
    ("cumulative_retrieval_ms", "Cumulative retrieval time."),
    ("cumulative_other_ms", "Cumulative other time."),
    ("episode_latency_ms", "Sequential episode latency, the sum of the four categories."),
)
_NONOVERLAP = (
    "Step groups do not overlap, so sequential episode latency is the sum of "
    "inference, tool, retrieval, and other durations."
)
_LABEL = "analytical sequential episode latency estimate"
_RECORDED_ASSUMPTIONS = (
    "Durations and totals are milliseconds.",
    "Each group duration is multiplied by its repeat count. Repeated steps are not expanded.",
    _NONOVERLAP,
    "Cumulative inference time is reported separately from total episode latency.",
    "Outputs are analytical estimates derived from the supplied durations.",
    (
        "Arithmetic is IEEE-754 binary64. Positive comparisons use relative tolerance "
        "1e-12 and absolute tolerance 0."
    ),
    (
        "The supported domain is 1 to 32 groups, repeat counts from 0 through 1000000000, "
        f"nonnegative finite durations at most {_FLOAT_MAX} ms, and category totals at most "
        f"{_MAX_TOTAL_MS} ms."
    ),
)


class EpisodeLatencyEstimate(BaseModel):
    """Category totals and the sequential episode latency, in milliseconds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cumulative_inference_ms: StrictFloat
    cumulative_tool_ms: StrictFloat
    cumulative_retrieval_ms: StrictFloat
    cumulative_other_ms: StrictFloat
    episode_latency_ms: StrictFloat
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_episode_latency(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one latency request before any output record is created."""
    supplied = dict(raw)
    claimed = supplied.pop("group_count", None)
    if "group_count" in raw and type(claimed) is not int:
        raise ContractViolation("INVALID_PARAMETER", "group_count requires an int")
    resolved = _checked(experiment, supplied)
    repeats, durations = _groups(resolved)
    if claimed is not None and claimed != len(repeats):
        raise ContractViolation("INVALID_PARAMETER", "group count does not match the supplied groups")
    resolved["repeat_counts"] = repeats
    for key, values in durations.items():
        resolved[key] = values
    resolved["group_count"] = len(repeats)
    _totals(repeats, durations)
    return _checked(experiment, resolved)


def estimate_episode_latency(raw: Mapping[str, Any] | None = None) -> EpisodeLatencyEstimate:
    """Validate raw or already resolved inputs, then estimate."""
    experiment = _descriptor()
    resolved = resolve_episode_latency(experiment, {} if raw is None else raw)
    repeats, durations = _groups(resolved)
    inference, tool, retrieval, other, total = _totals(repeats, durations)
    values = (inference, tool, retrieval, other, total)
    outputs = tuple(
        OutputValue(
            output_id=output_id,
            scalar=ScalarValue(state="finite", value=value, unit="ms"),
        )
        for (output_id, _description), value in zip(_OUTPUTS, values, strict=True)
    )
    return EpisodeLatencyEstimate(
        cumulative_inference_ms=inference,
        cumulative_tool_ms=tool,
        cumulative_retrieval_ms=retrieval,
        cumulative_other_ms=other,
        episode_latency_ms=total,
        assumptions=_assumptions(experiment.assumptions),
        outputs=outputs,
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == LATENCY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged episode-latency descriptor is missing")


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


def _groups(resolved: Mapping[str, Any]) -> tuple[tuple[int, ...], dict[str, tuple[float, ...]]]:
    repeats = _repeats(resolved["repeat_counts"])
    durations = {key: _durations(resolved[key], key) for key in _CATEGORIES}
    width = len(repeats)
    if any(len(values) != width for values in durations.values()):
        raise ContractViolation("INVALID_PARAMETER", "latency groups must have equal lengths")
    if width == 0:
        raise ContractViolation("INVALID_PARAMETER", "episode must contain at least one group")
    if width > _MAX_GROUPS:
        raise ContractViolation("INVALID_PARAMETER", "episode exceeds its group bound")
    return repeats, durations


def _repeats(value: object) -> tuple[int, ...]:
    items = _sequence(value, "repeat_counts")
    repeats: list[int] = []
    for item in items:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "repeat counts must be integers")
        if item < 0 or item > _MAX_REPEAT:
            raise ContractViolation("INVALID_PARAMETER", "repeat count is outside the supported domain")
        repeats.append(item)
    return tuple(repeats)


def _durations(value: object, key: str) -> tuple[float, ...]:
    items = _sequence(value, key)
    durations: list[float] = []
    for item in items:
        if type(item) is not float or not math.isfinite(item) or item < 0 or item > _FLOAT_MAX:
            raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the supported domain")
        durations.append(item)
    return tuple(durations)


def _sequence(value: object, key: str) -> tuple[object, ...]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a list")
    return tuple(value)


def _totals(
    repeats: tuple[int, ...],
    durations: dict[str, tuple[float, ...]],
) -> tuple[float, float, float, float, float]:
    totals = [
        _category(repeats, durations[key], key)
        for key in _CATEGORIES
    ]
    total = _accumulate(totals, "episode_latency_ms")
    return totals[0], totals[1], totals[2], totals[3], total


def _category(repeats: tuple[int, ...], durations: tuple[float, ...], key: str) -> float:
    contributions: list[float] = []
    for repeat, duration in zip(repeats, durations, strict=True):
        product = repeat * duration
        if repeat > 0 and duration > 0 and product == 0.0:
            raise ContractViolation("INVALID_PARAMETER", "episode arithmetic underflowed to zero")
        if not math.isfinite(product) or product < 0:
            raise ContractViolation("INVALID_PARAMETER", "episode arithmetic is outside the supported domain")
        contributions.append(product)
    return _accumulate(contributions, key)


def _accumulate(contributions: list[float], key: str) -> float:
    total = 0.0
    for contribution in contributions:
        total += contribution
        if not math.isfinite(total):
            raise ContractViolation("INVALID_PARAMETER", "episode arithmetic is outside the supported domain")
        if total > _MAX_TOTAL_MS:
            raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds the declared total")
    return total


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
