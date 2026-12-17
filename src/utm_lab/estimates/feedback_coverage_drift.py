"""Synthetic feedback coverage and observed-binary total variation.

C13-A12 and Code 13.3.py, p. 320, and C13-A13 on drift are the public
references. Aggregate fixture inputs and total variation on observed binary
feedback are supplementary. Pending counts contribute only to the window total.
"""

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
from utm_lab.contracts.units import FEEDBACK_EXPERIMENT_ID

_FIELDS = ("corrections", "known_noncorrections", "pending")
_BASELINE = "baseline"
_CURRENT = "current"
_TOTAL = "count_total"
_COUNT_MAX = 10_000
_AGGREGATE_MAX = 40_000
_ZERO_OBSERVED = "zero_observed_count"
_ZERO_TOTAL = "zero_total_count"
_TABLE_ROW_LIMIT = 1


class FeedbackCoverage(BaseModel):
    """Window counts, coverage, correction rates, and total variation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    baseline: tuple[StrictInt, StrictInt, StrictInt]
    current: tuple[StrictInt, StrictInt, StrictInt]
    baseline_observed: StrictInt
    baseline_total: StrictInt
    current_observed: StrictInt
    current_total: StrictInt
    baseline_rate: float | None
    current_rate: float | None
    baseline_coverage: float | None
    current_coverage: float | None
    tv_numerator: int | None
    tv_denominator: int | None
    total_variation: float | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_feedback_coverage(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate both windows and the aggregate bound before a lease."""
    unknown = set(supplied) - {_BASELINE, _CURRENT, _TOTAL}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    baseline = _window(supplied, _BASELINE)
    current = _window(supplied, _CURRENT)
    aggregate = sum(baseline) + sum(current)
    if aggregate > _AGGREGATE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "aggregate exceeds its bound")
    _declared_total(supplied, aggregate)
    return _checked(
        experiment,
        {
            _BASELINE: list(baseline),
            _CURRENT: list(current),
            _TOTAL: aggregate,
        },
    )


def estimate_feedback_coverage(raw: Mapping[str, Any] | None = None) -> FeedbackCoverage:
    """Resolve one pair of synthetic windows, then compare them."""
    experiment = _descriptor()
    resolved = resolve_feedback_coverage(experiment, {} if raw is None else raw)
    return evaluate_feedback_coverage(resolved)


def evaluate_feedback_coverage(resolved: Mapping[str, Any]) -> FeedbackCoverage:
    """Compare windows that have already passed validation."""
    baseline = _triple(resolved[_BASELINE])
    current = _triple(resolved[_CURRENT])
    baseline_observed = baseline[0] + baseline[1]
    current_observed = current[0] + current[1]
    baseline_total = baseline_observed + baseline[2]
    current_total = current_observed + current[2]
    baseline_rate, baseline_rate_reason = _ratio(baseline[0], baseline_observed, _ZERO_OBSERVED)
    current_rate, current_rate_reason = _ratio(current[0], current_observed, _ZERO_OBSERVED)
    baseline_coverage, baseline_coverage_reason = _ratio(
        baseline_observed,
        baseline_total,
        _ZERO_TOTAL,
    )
    current_coverage, current_coverage_reason = _ratio(
        current_observed,
        current_total,
        _ZERO_TOTAL,
    )
    if baseline_observed == 0 or current_observed == 0:
        numerator: int | None = None
        denominator: int | None = None
        distance: float | None = None
        distance_reason: str | None = _ZERO_OBSERVED
    else:
        numerator = abs(baseline[0] * current_observed - current[0] * baseline_observed)
        denominator = baseline_observed * current_observed
        distance = numerator / denominator
        distance_reason = None
    evidence = _evidence(
        baseline_rate,
        baseline_rate_reason,
        current_rate,
        current_rate_reason,
        baseline_coverage,
        baseline_coverage_reason,
        current_coverage,
        current_coverage_reason,
        numerator,
        denominator,
        distance_reason,
    )
    return FeedbackCoverage(
        baseline=baseline,
        current=current,
        baseline_observed=baseline_observed,
        baseline_total=baseline_total,
        current_observed=current_observed,
        current_total=current_total,
        baseline_rate=baseline_rate,
        current_rate=current_rate,
        baseline_coverage=baseline_coverage,
        current_coverage=current_coverage,
        tv_numerator=numerator,
        tv_denominator=denominator,
        total_variation=distance,
        evidence=evidence,
        outputs=_outputs(
            baseline,
            current,
            baseline_observed,
            baseline_total,
            current_observed,
            current_total,
            baseline_rate,
            baseline_rate_reason,
            current_rate,
            current_rate_reason,
            baseline_coverage,
            baseline_coverage_reason,
            current_coverage,
            current_coverage_reason,
            numerator,
            denominator,
            distance,
            distance_reason,
        ),
    )


def _window(supplied: Mapping[str, Any], name: str) -> tuple[int, int, int]:
    if name not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    value = supplied[name]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if isinstance(value, Mapping):
        unknown = set(value) - set(_FIELDS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", f"{name} contains an unknown key")
        missing = [key for key in _FIELDS if key not in value]
        if missing:
            raise ContractViolation("INVALID_PARAMETER", f"{name}.{missing[0]} is required")
        counts = tuple(_count(value[key], f"{name}.{key}") for key in _FIELDS)
    elif isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires the three named counts")
    else:
        counts = tuple(_count(item, name) for item in value)
    return counts[0], counts[1], counts[2]


def _count(value: Any, name: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if value < 0 or value > _COUNT_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return value


def _declared_total(supplied: Mapping[str, Any], aggregate: int) -> None:
    if _TOTAL not in supplied:
        return
    value = supplied[_TOTAL]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "count_total rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "count_total requires an int")
    if value != aggregate:
        raise ContractViolation("INVALID_PARAMETER", "count_total does not match the supplied counts")


def _triple(value: Sequence[int]) -> tuple[int, int, int]:
    return value[0], value[1], value[2]


def _ratio(numerator: int, denominator: int, reason: str) -> tuple[float | None, str | None]:
    if denominator == 0:
        return None, reason
    return numerator / denominator, None


def _evidence(
    baseline_rate: float | None,
    baseline_rate_reason: str | None,
    current_rate: float | None,
    current_rate_reason: str | None,
    baseline_coverage: float | None,
    baseline_coverage_reason: str | None,
    current_coverage: float | None,
    current_coverage_reason: str | None,
    numerator: int | None,
    denominator: int | None,
    distance_reason: str | None,
) -> str:
    distance = distance_reason if numerator is None else f"{numerator}/{denominator}"
    return "|".join(
        (
            _text(baseline_rate, baseline_rate_reason),
            _text(current_rate, current_rate_reason),
            _text(baseline_coverage, baseline_coverage_reason),
            _text(current_coverage, current_coverage_reason),
            distance,
        )
    )


def _text(value: float | None, reason: str | None) -> str:
    if value is None:
        return reason or _ZERO_OBSERVED
    return str(value)


def _outputs(
    baseline: tuple[int, int, int],
    current: tuple[int, int, int],
    baseline_observed: int,
    baseline_total: int,
    current_observed: int,
    current_total: int,
    baseline_rate: float | None,
    baseline_rate_reason: str | None,
    current_rate: float | None,
    current_rate_reason: str | None,
    baseline_coverage: float | None,
    baseline_coverage_reason: str | None,
    current_coverage: float | None,
    current_coverage_reason: str | None,
    numerator: int | None,
    denominator: int | None,
    distance: float | None,
    distance_reason: str | None,
) -> tuple[OutputValue, ...]:
    return (
        _count_output("baseline_corrections", baseline[0]),
        _count_output("baseline_known_noncorrections", baseline[1]),
        _count_output("baseline_pending", baseline[2]),
        _count_output("baseline_observed", baseline_observed),
        _count_output("baseline_total", baseline_total),
        _count_output("current_corrections", current[0]),
        _count_output("current_known_noncorrections", current[1]),
        _count_output("current_pending", current[2]),
        _count_output("current_observed", current_observed),
        _count_output("current_total", current_total),
        _ratio_output("baseline_correction_rate", baseline_rate, baseline_rate_reason),
        _ratio_output("current_correction_rate", current_rate, current_rate_reason),
        _ratio_output("baseline_coverage", baseline_coverage, baseline_coverage_reason),
        _ratio_output("current_coverage", current_coverage, current_coverage_reason),
        _ratio_output("tv_numerator", numerator, distance_reason),
        _ratio_output("tv_denominator", denominator, distance_reason),
        _ratio_output("total_variation", distance, distance_reason),
    )


def _ratio_output(output_id: str, value: object, reason: str | None) -> OutputValue:
    if value is None:
        cell = ScalarValue(state="unavailable", reason_code=reason or _ZERO_OBSERVED, unit="ratio")
    elif type(value) is int:
        cell = ScalarValue(state="finite", value=value, unit="count")
    else:
        cell = ScalarValue(state="finite", value=value, unit="ratio")
    return _table(output_id, cell)


def _table(output_id: str, cell: ScalarValue) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit="ratio"),),
            rows=((cell,),),
            total_count=1,
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )


def _count_output(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == FEEDBACK_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged feedback coverage descriptor is missing")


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
