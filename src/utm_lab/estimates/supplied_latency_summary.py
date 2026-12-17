"""Descriptive summary of caller-supplied latency samples.

Every sample is kept in its supplied order. The mean is a stable binary64
sum divided by the count. The median uses an ascending copy and averages the
middle pair when the count is even. Nearest-rank p95 uses

    rank = (95*n + 99) // 100
    p95 = sorted_samples[rank-1]

with rank one-based. No sample is trimmed. C05-W02 and Code 5.2.py, pp.
129-130, are the public references for these summary conventions.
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
from utm_lab.contracts.units import LATENCY_SUMMARY_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count

_MAX_COUNT = 24
_MAX_MAGNITUDE = 8.0
_MAX_ACCUMULATION = 32.0
_MAX_WORK = 210
_MAX_STORAGE = 234
_MAX_SERIAL = 29
_LABEL = "descriptive summary of caller-supplied latency samples"
_DERIVED_KEYS = ("sample_count",)
_RECORDED_ASSUMPTIONS = (
    "Results are descriptive statistics of caller-supplied latency samples.",
    "Durations are seconds per call. Every supplied sample is included.",
    "No trimming, warmup exclusion, interpolation, or outlier removal is applied.",
    "The mean uses a stable binary64 sum. An even median averages the middle pair.",
    "Nearest-rank p95 uses rank = (95*n + 99) // 100 and selects that one-based sample.",
    "Outputs are analytical summaries of the supplied samples. Arithmetic is binary64.",
    (
        "Bounds: 24 samples; magnitude 8; safe accumulation is n * max(sample), at most 32; "
        "sorting work is the strict inversion count, at most 210; "
        "storage is n plus that count, at most 234; "
        "serialized cells are n + 5, plus another n when the maximum exceeds 1, at most 29."
    ),
)


class SuppliedLatencyResult(BaseModel):
    """Raw samples and their descriptive latency summary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    samples: tuple[float, ...]
    sample_count: StrictInt
    mean: float
    median: float
    p95_rank: StrictInt
    p95: float
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_supplied_latency_summary(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate sample bounds before any summary statistic is computed."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    samples = _samples(supplied)
    _bounds(samples)
    if claimed["sample_count"] is not None and claimed["sample_count"] != len(samples):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "sample_count does not match the supplied samples",
        )
    return _checked(experiment, {"samples": samples, "sample_count": len(samples)})


def estimate_supplied_latency_summary(
    raw: Mapping[str, Any] | None = None,
) -> SuppliedLatencyResult:
    """Validate a latency request, then summarize the supplied samples."""
    experiment = _descriptor()
    resolved = resolve_supplied_latency_summary(experiment, {} if raw is None else raw)
    return _summarize(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == LATENCY_SUMMARY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged latency-summary descriptor is missing")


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


def _samples(supplied: Mapping[str, Any]) -> tuple[float, ...]:
    if "samples" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "samples is required")
    value = supplied["samples"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "samples rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "samples requires a sequence")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "samples requires a nonempty sequence")
    return tuple(_duration(item) for item in value)


def _duration(item: object) -> float:
    if item is None:
        raise ContractViolation("INVALID_PARAMETER", "samples rejects explicit null")
    if type(item) is bool or type(item) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", "samples must be finite numbers")
    if type(item) is int:
        if abs(item) > _MAX_MAGNITUDE:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "samples magnitude exceeds the declared bound",
            )
        number = float(item)
    else:
        if not math.isfinite(item):
            raise ContractViolation("INVALID_PARAMETER", "samples rejects nonfinite values")
        if abs(item) > _MAX_MAGNITUDE:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "samples magnitude exceeds the declared bound",
            )
        number = item
    if number <= 0.0:
        raise ContractViolation("INVALID_PARAMETER", "samples must be strictly positive")
    return number


def _bounds(samples: tuple[float, ...]) -> None:
    count = len(samples)
    if count > _MAX_COUNT:
        raise ContractViolation("INVALID_PARAMETER", "sample count exceeds the declared bound")
    maximum = max(samples)
    if count * maximum > _MAX_ACCUMULATION:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "safe accumulation exceeds the declared bound",
        )
    inversions = _inversions(samples)
    if count + inversions > _MAX_STORAGE:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "intermediate storage exceeds the declared bound",
        )
    if _serial(count, maximum) > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized output exceeds the declared bound",
        )
    if inversions > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "sorting work exceeds the declared bound")


def _inversions(samples: Sequence[float]) -> int:
    found = 0
    for left, earlier in enumerate(samples):
        for later in samples[left + 1 :]:
            if earlier > later:
                found += 1
    return found


def _serial(count: int, maximum: float) -> int:
    doubled = count if maximum > 1.0 else 0
    return count + 5 + doubled


def _summarize(
    experiment: ExperimentDescriptor,
    resolved: Mapping[str, Any],
) -> SuppliedLatencyResult:
    samples = tuple(float(item) for item in resolved["samples"])
    mean = _mean(samples)
    median = _median(samples)
    rank, percentile = _nearest_rank(samples)
    _require_finite(mean, median, percentile)
    return SuppliedLatencyResult(
        samples=samples,
        sample_count=len(samples),
        mean=mean,
        median=median,
        p95_rank=rank,
        p95=percentile,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(samples, mean, median, rank, percentile),
    )


def _mean(samples: Sequence[float]) -> float:
    return math.fsum(samples) / len(samples)


def _median(samples: Sequence[float]) -> float:
    ordered = sorted(samples)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _nearest_rank(samples: Sequence[float]) -> tuple[int, float]:
    ordered = sorted(samples)
    rank = (95 * len(ordered) + 99) // 100
    return rank, ordered[rank - 1]


def _require_finite(mean: float, median: float, percentile: float) -> None:
    if any(not math.isfinite(value) or value < 0.0 for value in (mean, median, percentile)):
        raise ContractViolation("INVALID_PARAMETER", "latency arithmetic is not finite")


def _outputs(
    samples: tuple[float, ...],
    mean: float,
    median: float,
    rank: int,
    percentile: float,
) -> tuple[OutputValue, ...]:
    return (
        _sample_table(samples),
        _count("sample_count", len(samples)),
        _seconds("mean", mean),
        _seconds("median", median),
        _count("p95_rank", rank),
        _seconds("p95", percentile),
    )


def _sample_table(samples: tuple[float, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=sample, unit="s"),
        )
        for index, sample in enumerate(samples, start=1)
    )
    return OutputValue(
        output_id="samples",
        table=TablePayload(
            column_ids=("sample_index", "duration_s"),
            columns=(
                ColumnSpec(column_id="sample_index", value_type="int", unit="index"),
                ColumnSpec(column_id="duration_s", value_type="finite_float", unit="s"),
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=64,
        ),
    )


def _seconds(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="s"),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
