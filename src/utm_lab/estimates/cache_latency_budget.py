"""Analytical mean latency of complete synthetic hit and miss paths.

C12-M02, p. 291, and the solved exercise on p. 299 are the public references.
Basis-point resolution, exact target comparisons, and integer feasible-interval
calculation are supplementary. Durations are caller-supplied path estimates
in milliseconds.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    model_validator,
)

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import CACHE_EXPERIMENT_ID

_DENOMINATOR = 10_000
_MAX_MS = 180
_MAX_BPS = 10_000
_MAX_PRODUCT = 1_800_000
_MAX_INTERVAL = 1_800_179
_MAX_SERIAL = 22
_TABLE_ROW_LIMIT = 16
_SUPPLIED_KEYS = ("hit_ms", "miss_ms", "hit_bps", "target_ms")


class CacheLatencyEstimate(BaseModel):
    """Exact numerator, analytical mean, and a feasible hit-rate interval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hit_ms: StrictInt
    miss_ms: StrictInt
    hit_bps: StrictInt
    target_ms: StrictInt
    numerator: StrictInt
    denominator: StrictInt
    estimated_mean_ms: StrictFloat
    target_met: StrictBool
    lower_bps: StrictInt | None
    upper_bps: StrictInt | None
    outputs: tuple[OutputValue, ...]

    @model_validator(mode="after")
    def bounds_are_paired(self) -> "CacheLatencyEstimate":
        if (self.lower_bps is None) != (self.upper_bps is None):
            raise ValueError("interval bounds must both be present or both be absent")
        return self


def resolve_cache_latency(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate magnitudes and products before a lease or a handler runs."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    hit_ms = _field(supplied, "hit_ms", _MAX_MS)
    miss_ms = _field(supplied, "miss_ms", _MAX_MS)
    hit_bps = _field(supplied, "hit_bps", _MAX_BPS)
    target_ms = _field(supplied, "target_ms", _MAX_MS)
    _products(hit_ms, miss_ms, hit_bps, target_ms)
    _interval_bound(hit_ms, miss_ms, target_ms)
    estimate = evaluate_cache_latency(hit_ms, miss_ms, hit_bps, target_ms)
    if serialized_size(estimate) > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized output exceeds the declared bound",
        )
    return _checked(
        experiment,
        {
            "hit_ms": hit_ms,
            "miss_ms": miss_ms,
            "hit_bps": hit_bps,
            "target_ms": target_ms,
        },
    )


def estimate_cache_latency(raw: Mapping[str, Any] | None = None) -> CacheLatencyEstimate:
    """Resolve one request, then return its analytical mean and interval."""
    experiment = _descriptor()
    resolved = resolve_cache_latency(experiment, {} if raw is None else raw)
    estimate = evaluate_cache_latency(
        resolved["hit_ms"],
        resolved["miss_ms"],
        resolved["hit_bps"],
        resolved["target_ms"],
    )
    return estimate.model_copy(update={"outputs": _outputs(estimate)})


def evaluate_cache_latency(
    hit_ms: int,
    miss_ms: int,
    hit_bps: int,
    target_ms: int,
) -> CacheLatencyEstimate:
    """Compare the exact numerator with the target and solve the interval."""
    numerator = hit_bps * hit_ms + (_DENOMINATOR - hit_bps) * miss_ms
    lower, upper = _interval(hit_ms, miss_ms, target_ms)
    return CacheLatencyEstimate(
        hit_ms=hit_ms,
        miss_ms=miss_ms,
        hit_bps=hit_bps,
        target_ms=target_ms,
        numerator=numerator,
        denominator=_DENOMINATOR,
        estimated_mean_ms=numerator / _DENOMINATOR,
        target_met=numerator <= _DENOMINATOR * target_ms,
        lower_bps=lower,
        upper_bps=upper,
        outputs=(),
    )


def serialized_size(estimate: CacheLatencyEstimate) -> int:
    """Count digits in the numerator, denominator, flag, and any bounds."""
    size = _digits(estimate.numerator) + _digits(estimate.denominator) + 1
    if estimate.lower_bps is None or estimate.upper_bps is None:
        return size
    return size + _digits(estimate.lower_bps) + _digits(estimate.upper_bps)


def _interval(hit_ms: int, miss_ms: int, target_ms: int) -> tuple[int | None, int | None]:
    if hit_ms == miss_ms:
        if hit_ms <= target_ms:
            return 0, _MAX_BPS
        return None, None
    if hit_ms < miss_ms:
        difference = miss_ms - hit_ms
        span = _DENOMINATOR * (miss_ms - target_ms)
        lower = (span + difference - 1) // difference
        if lower > _MAX_BPS:
            return None, None
        return max(lower, 0), _MAX_BPS
    difference = hit_ms - miss_ms
    upper = (_DENOMINATOR * (target_ms - miss_ms)) // difference
    if upper < 0:
        return None, None
    return 0, min(upper, _MAX_BPS)


def _field(supplied: Mapping[str, Any], key: str, limit: int) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0 or value > limit:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the declared range")
    return value


def _products(hit_ms: int, miss_ms: int, hit_bps: int, target_ms: int) -> None:
    weighted_hit = hit_bps * hit_ms
    weighted_miss = (_DENOMINATOR - hit_bps) * miss_ms
    values = (
        weighted_hit,
        weighted_miss,
        weighted_hit + weighted_miss,
        _DENOMINATOR * target_ms,
        _DENOMINATOR * abs(hit_ms - miss_ms),
    )
    if any(value > _MAX_PRODUCT for value in values):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "intermediate product exceeds the declared bound",
        )


def _interval_bound(hit_ms: int, miss_ms: int, target_ms: int) -> None:
    if hit_ms == miss_ms:
        return
    if hit_ms < miss_ms:
        span = _DENOMINATOR * (miss_ms - target_ms)
        magnitude = abs(span + (miss_ms - hit_ms) - 1)
    else:
        magnitude = abs(_DENOMINATOR * (target_ms - miss_ms))
    if magnitude > _MAX_INTERVAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "interval arithmetic exceeds the declared bound",
        )


def _digits(value: int) -> int:
    if value == 0:
        return 1
    return len(str(abs(value)))


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CACHE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged cache latency descriptor is missing")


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


def _outputs(estimate: CacheLatencyEstimate) -> tuple[OutputValue, ...]:
    if estimate.lower_bps is None or estimate.upper_bps is None:
        rows: tuple[tuple[ScalarValue, ...], ...] = ()
        feasible = 0
    else:
        rows = (
            (
                ScalarValue(state="finite", value=estimate.lower_bps, unit="bps"),
                ScalarValue(state="finite", value=estimate.upper_bps, unit="bps"),
            ),
        )
        feasible = 1
    return (
        _count("numerator", estimate.numerator),
        _count("denominator", estimate.denominator),
        OutputValue(
            output_id="estimated_mean_ms",
            scalar=ScalarValue(state="finite", value=estimate.estimated_mean_ms, unit="ms"),
        ),
        _count("target_met", 1 if estimate.target_met else 0),
        _count("feasible", feasible),
        _table(rows),
    )


def _table(rows: tuple[tuple[ScalarValue, ...], ...]) -> OutputValue:
    return OutputValue(
        output_id="feasible_interval",
        table=TablePayload(
            column_ids=("lower_bps", "upper_bps"),
            columns=(
                ColumnSpec(column_id="lower_bps", value_type="int", unit=None),
                ColumnSpec(column_id="upper_bps", value_type="int", unit=None),
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
