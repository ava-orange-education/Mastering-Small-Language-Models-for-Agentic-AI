"""Capability retention percentages and acceptance gates on supplied scores.

Each matched component uses one higher-is-better metric with a meaningful zero.
A positive base yields a retention percentage, including tiny baselines, signed
ratios, and ratios above 100. A nonpositive base leaves that percentage
unavailable. The mean is the arithmetic mean of the available percentages.
Target gain and mean retention use inclusive thresholds. Gate failure is a
completed diagnostic. Supplied operands stay immutable. Arithmetic is IEEE-754
binary64.

C07-M10 and Chapter 7 section 5, pp. 177-179, are the public references.
Figure 7.6, p. 179, is illustrative context.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import CAPABILITY_EXPERIMENT_ID

_MAX_COMPONENTS = 8
_MAX_MAGNITUDE = 100
_MAX_DIFFERENCE = 160.0
_MAX_RATIO = 1000.0
_MAX_ACCUMULATION = 4000.0
_MAX_WORK = 70
_MAX_SERIAL = 74
_TABLE_ROW_LIMIT = 64
_NONPOSITIVE = "nonpositive_baseline"
_NO_ELIGIBLE = "no_eligible_retention"
_DERIVED_KEYS = ("component_count",)
_SCORE_KEYS = ("base_scores", "adapted_scores")
_THRESHOLD_KEYS = (
    "tiny_threshold",
    "base_target",
    "adapted_target",
    "minimum_target_gain",
    "minimum_retention",
)
_RECORDED_ASSUMPTIONS = (
    "Each matched component uses one higher-is-better metric with a meaningful zero.",
    "difference_i = adapted_i - base_i. A positive base has retention 100 * adapted / base.",
    "A nonpositive base makes that retention unavailable, reason nonpositive_baseline.",
    "The mean includes every available retention, including tiny baselines, signed ratios, and ratios above 100.",
    "No eligible component makes the mean unavailable, reason no_eligible_retention.",
    "target_gain = adapted_target - base_target. Target and retention gates use >=. Overall pass requires every gate.",
    "A tiny baseline is a positive base strictly below the tiny threshold. Equality is not tiny.",
    "Arithmetic is IEEE-754 binary64. Comparisons use relative and absolute tolerance 1e-12.",
    (
        "Bounds: 8 components; magnitude 100; absolute difference 160; absolute retention 1000; "
        "absolute retention sum 4000; work 5*components + 5*eligible at most 70; "
        "serialized cells 8*components + 5*unavailable at most 74."
    ),
)


class CapabilityRetentionResult(BaseModel):
    """Per-component retention, the mean, and the three acceptance gates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_scores: tuple[float, ...]
    adapted_scores: tuple[float, ...]
    tiny_threshold: float
    base_target: float
    adapted_target: float
    minimum_target_gain: float
    minimum_retention: float
    required_behavior: StrictBool
    differences: tuple[float, ...]
    retentions: tuple[float | None, ...]
    retention_reasons: tuple[str | None, ...]
    tiny_baseline: tuple[bool, ...]
    eligible_count: int
    mean_retention: float | None
    mean_reason: str | None
    target_gain: float
    target_gate: StrictBool
    retention_gate: StrictBool
    behavior_gate: StrictBool
    overall_pass: StrictBool
    outputs: tuple[OutputValue, ...]


def resolve_capability_retention(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate scores and thresholds before any retention evaluation."""
    raw = dict(supplied)
    for key in _DERIVED_KEYS:
        raw.pop(key, None)
    base = _sequence(raw, "base_scores")
    adapted = _sequence(raw, "adapted_scores")
    if len(base) != len(adapted):
        raise ContractViolation("INVALID_PARAMETER", "component sequences are misaligned")
    thresholds = {key: _required_number(raw, key) for key in _THRESHOLD_KEYS}
    behavior = _behavior(raw, "required_behavior")
    if thresholds["tiny_threshold"] <= 0:
        raise ContractViolation("INVALID_PARAMETER", "tiny_threshold must be positive")
    count = len(base)
    _bounds(base, adapted, thresholds["tiny_threshold"])
    if "component_count" in supplied and (
        type(supplied["component_count"]) is not int or supplied["component_count"] != count
    ):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "component_count does not match the supplied sequences",
        )
    checked = {
        "base_scores": base,
        "adapted_scores": adapted,
        **thresholds,
        "required_behavior": behavior,
        "component_count": count,
    }
    return _checked(experiment, checked)


def estimate_capability_retention(
    raw: Mapping[str, Any] | None = None,
) -> CapabilityRetentionResult:
    """Validate a retention request, then evaluate its gates."""
    experiment = _descriptor()
    resolved = resolve_capability_retention(experiment, {} if raw is None else raw)
    return _estimate(resolved)


def _estimate(resolved: Mapping[str, Any]) -> CapabilityRetentionResult:
    evaluated = _evaluate(
        resolved["base_scores"],
        resolved["adapted_scores"],
        resolved["tiny_threshold"],
        resolved["base_target"],
        resolved["adapted_target"],
        resolved["minimum_target_gain"],
        resolved["minimum_retention"],
        resolved["required_behavior"],
    )
    return CapabilityRetentionResult(
        base_scores=resolved["base_scores"],
        adapted_scores=resolved["adapted_scores"],
        tiny_threshold=resolved["tiny_threshold"],
        base_target=resolved["base_target"],
        adapted_target=resolved["adapted_target"],
        minimum_target_gain=resolved["minimum_target_gain"],
        minimum_retention=resolved["minimum_retention"],
        required_behavior=resolved["required_behavior"],
        differences=evaluated[0],
        retentions=evaluated[1],
        retention_reasons=evaluated[2],
        tiny_baseline=evaluated[3],
        eligible_count=evaluated[4],
        mean_retention=evaluated[5],
        mean_reason=evaluated[6],
        target_gain=evaluated[7],
        target_gate=evaluated[8],
        retention_gate=evaluated[9],
        behavior_gate=evaluated[10],
        overall_pass=evaluated[11],
        outputs=_outputs(*evaluated),
    )


def _evaluate(
    base: Sequence[float],
    adapted: Sequence[float],
    tiny_threshold: float,
    base_target: float,
    adapted_target: float,
    minimum_target_gain: float,
    minimum_retention: float,
    required_behavior: bool,
) -> tuple[Any, ...]:
    differences: list[float] = []
    retentions: list[float | None] = []
    reasons: list[str | None] = []
    flags: list[bool] = []
    available: list[float] = []
    for base_score, adapted_score in zip(base, adapted, strict=True):
        difference = adapted_score - base_score
        if not math.isfinite(difference):
            raise ContractViolation("INVALID_PARAMETER", "retention arithmetic is not finite")
        differences.append(difference)
        if base_score <= 0:
            retentions.append(None)
            reasons.append(_NONPOSITIVE)
            flags.append(False)
            continue
        retention = 100.0 * adapted_score / base_score
        if not math.isfinite(retention):
            raise ContractViolation("INVALID_PARAMETER", "retention arithmetic is not finite")
        retentions.append(retention)
        reasons.append(None)
        flags.append(base_score < tiny_threshold)
        available.append(retention)
    if available:
        mean: float | None = math.fsum(available) / len(available)
        mean_reason = None
        if not math.isfinite(mean):
            raise ContractViolation("INVALID_PARAMETER", "retention arithmetic is not finite")
    else:
        mean = None
        mean_reason = _NO_ELIGIBLE
    target_gain = adapted_target - base_target
    if not math.isfinite(target_gain):
        raise ContractViolation("INVALID_PARAMETER", "retention arithmetic is not finite")
    target_gate = target_gain >= minimum_target_gain
    retention_gate = mean is not None and mean >= minimum_retention
    behavior_gate = required_behavior
    overall_pass = target_gate and retention_gate and behavior_gate
    return (
        tuple(differences),
        tuple(retentions),
        tuple(reasons),
        tuple(flags),
        len(available),
        mean,
        mean_reason,
        target_gain,
        target_gate,
        retention_gate,
        behavior_gate,
        overall_pass,
    )


def _bounds(base: Sequence[float], adapted: Sequence[float], tiny_threshold: float) -> None:
    count = len(base)
    if count > _MAX_COMPONENTS:
        raise ContractViolation("INVALID_PARAMETER", "component count exceeds the declared bound")
    differences: list[float] = []
    available: list[float] = []
    for base_score, adapted_score in zip(base, adapted, strict=True):
        difference = adapted_score - base_score
        if abs(difference) > _MAX_DIFFERENCE:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "difference arithmetic exceeds the declared bound",
            )
        differences.append(difference)
        if base_score <= 0:
            continue
        if abs(adapted_score) / base_score > _MAX_RATIO / 100.0 or not math.isfinite(
            adapted_score / base_score
        ):
            raise ContractViolation(
                "INVALID_PARAMETER",
                "retention ratio exceeds the declared bound",
            )
        available.append(100.0 * adapted_score / base_score)
    accumulation = abs(math.fsum(available)) if available else 0.0
    if accumulation > _MAX_ACCUMULATION:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "mean accumulation exceeds the declared bound",
        )
    eligible = len(available)
    unavailable = count - eligible
    if 5 * count + 5 * eligible > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "aggregate work exceeds the declared bound")
    if 8 * count + 5 * unavailable > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized retention exceeds the declared bound",
        )
    if any(not math.isfinite(value) for value in (*differences, *available, tiny_threshold)):
        raise ContractViolation("INVALID_PARAMETER", "retention arithmetic is not finite")


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CAPABILITY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged capability retention descriptor is missing")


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


def _sequence(supplied: Mapping[str, Any], key: str) -> tuple[float, ...]:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be a nonempty sequence")
    return tuple(_number(item, key) for item in value)


def _required_number(supplied: Mapping[str, Any], key: str) -> float:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    return _number(supplied[key], key)


def _behavior(supplied: Mapping[str, Any], key: str) -> bool:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a bool")
    return value


def _number(item: object, key: str) -> float:
    if item is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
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


def _outputs(
    differences: Sequence[float],
    retentions: Sequence[float | None],
    reasons: Sequence[str | None],
    flags: Sequence[bool],
    eligible_count: int,
    mean: float | None,
    mean_reason: str | None,
    target_gain: float,
    target_gate: bool,
    retention_gate: bool,
    behavior_gate: bool,
    overall_pass: bool,
) -> tuple[OutputValue, ...]:
    return (
        _series("differences", "difference", differences, "value"),
        _retention_table(retentions, reasons),
        _flag_table(flags),
        _count("eligible_count", eligible_count),
        _mean_table(mean, mean_reason),
        _value("target_gain", target_gain),
        _count("target_gate", 1 if target_gate else 0),
        _count("retention_gate", 1 if retention_gate else 0),
        _count("behavior_gate", 1 if behavior_gate else 0),
        _count("overall_pass", 1 if overall_pass else 0),
    )


def _series(
    output_id: str,
    value_id: str,
    values: Sequence[float],
    unit: str,
) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=float(item), unit=unit),
        )
        for index, item in enumerate(values)
    )
    return _table(
        output_id,
        ("component", value_id),
        ("int", "finite_float"),
        rows,
    )


def _retention_table(
    retentions: Sequence[float | None],
    reasons: Sequence[str | None],
) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            _percent(retentions[index], reasons[index]),
        )
        for index in range(len(retentions))
    )
    return _table("retentions", ("component", "retention"), ("int", "tagged_scalar"), rows)


def _flag_table(flags: Sequence[bool]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=1 if flag else 0, unit="count"),
        )
        for index, flag in enumerate(flags)
    )
    return _table("tiny_baselines", ("component", "tiny_baseline"), ("int", "int"), rows)


def _mean_table(mean: float | None, reason: str | None) -> OutputValue:
    return _table(
        "mean_retention",
        ("mean_retention",),
        ("tagged_scalar",),
        ((_percent(mean, reason),),),
    )


def _percent(value: float | None, reason: str | None) -> ScalarValue:
    if value is None:
        return ScalarValue(state="unavailable", reason_code=reason or _NONPOSITIVE, unit="percent")
    return ScalarValue(state="finite", value=value, unit="percent")


def _value(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="value"),
    )


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    value_types: tuple[str, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=column_ids,
            columns=tuple(
                ColumnSpec(column_id=column_id, value_type=value_type, unit=None)  # type: ignore[arg-type]
                for column_id, value_type in zip(column_ids, value_types, strict=True)
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )
