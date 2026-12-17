"""Exact basis-point score for a synthetic retraining review.

C13-M04 and Chapter 13 section 4, p. 313, are the public references. Integer
basis points, normalized weights, the inclusive threshold, and the decision
codes are supplementary.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
)

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import RETRAIN_EXPERIMENT_ID

_KEYS = (
    "data_drift",
    "performance_degradation",
    "policy_urgency",
    "business_impact",
)
_SIGNALS = "signals_bps"
_WEIGHTS = "weights_bps"
_THRESHOLD = "threshold_bps"
_POLICY = "mandatory_policy_review"
_SCALE = 10_000
_URGENCY_DENOMINATOR = 100_000_000
_POLICY_REQUIRED = "policy_required"
_THRESHOLD_MET = "threshold_met"
_BELOW = "below_threshold"
_DECISION_CODE = {_POLICY_REQUIRED: 1, _THRESHOLD_MET: 2, _BELOW: 3}


class RetrainingReview(BaseModel):
    """Exact numerator, normalized urgency, threshold bit, and decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    signals_bps: tuple[StrictInt, ...]
    weights_bps: tuple[StrictInt, ...]
    threshold_bps: StrictInt
    mandatory_policy_review: StrictBool
    numerator: StrictInt
    urgency: StrictFloat
    threshold_met: StrictInt
    decision: StrictStr
    decision_code: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_retraining_review(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate basis points, weights, and the policy flag before a lease."""
    unknown = set(supplied) - {_SIGNALS, _WEIGHTS, _THRESHOLD, _POLICY}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    signals = _vector(supplied, _SIGNALS)
    weights = _vector(supplied, _WEIGHTS)
    if sum(weights) != _SCALE:
        raise ContractViolation("INVALID_PARAMETER", "weights_bps must sum to 10000")
    threshold = _basis(supplied, _THRESHOLD)
    policy = _flag(supplied)
    return _checked(
        experiment,
        {
            _SIGNALS: list(signals),
            _WEIGHTS: list(weights),
            _THRESHOLD: threshold,
            _POLICY: policy,
        },
    )


def estimate_retraining_review(raw: Mapping[str, Any] | None = None) -> RetrainingReview:
    """Resolve one synthetic review, then score it with the exact numerator."""
    experiment = _descriptor()
    resolved = resolve_retraining_review(experiment, {} if raw is None else raw)
    return evaluate_retraining_review(resolved)


def evaluate_retraining_review(resolved: Mapping[str, Any]) -> RetrainingReview:
    """Score a request that has already passed validation."""
    return _review(resolved)


def _review(resolved: Mapping[str, Any]) -> RetrainingReview:
    signals = tuple(resolved[_SIGNALS])
    weights = tuple(resolved[_WEIGHTS])
    threshold = resolved[_THRESHOLD]
    policy = resolved[_POLICY]
    numerator = sum(signal * weight for signal, weight in zip(signals, weights, strict=True))
    urgency = numerator / _URGENCY_DENOMINATOR
    meets = numerator >= threshold * _SCALE
    if policy:
        decision = _POLICY_REQUIRED
    elif meets:
        decision = _THRESHOLD_MET
    else:
        decision = _BELOW
    return RetrainingReview(
        signals_bps=signals,
        weights_bps=weights,
        threshold_bps=threshold,
        mandatory_policy_review=policy,
        numerator=numerator,
        urgency=urgency,
        threshold_met=1 if meets else 0,
        decision=decision,
        decision_code=_DECISION_CODE[decision],
        outputs=_outputs(numerator, urgency, 1 if meets else 0, _DECISION_CODE[decision]),
    )


def _vector(supplied: Mapping[str, Any], name: str) -> tuple[int, ...]:
    if name not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    value = supplied[name]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if isinstance(value, Mapping):
        return _named_vector(value, name)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires the four named basis points")
    if len(value) != len(_KEYS):
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires the four named basis points")
    return tuple(_point(item, name) for item in value)


def _named_vector(value: Mapping[str, Any], name: str) -> tuple[int, ...]:
    unknown = set(value) - set(_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", f"{name} contains an unknown key")
    missing = [key for key in _KEYS if key not in value]
    if missing:
        raise ContractViolation("INVALID_PARAMETER", f"{name}.{missing[0]} is required")
    return tuple(_point(value[key], f"{name}.{key}") for key in _KEYS)


def _point(value: Any, name: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if value < 0 or value > _SCALE:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return value


def _basis(supplied: Mapping[str, Any], name: str) -> int:
    if name not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    return _point(supplied[name], name)


def _flag(supplied: Mapping[str, Any]) -> bool:
    if _POLICY not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "mandatory_policy_review is required")
    value = supplied[_POLICY]
    if value is None:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "mandatory_policy_review rejects explicit null",
        )
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", "mandatory_policy_review requires a bool")
    return value


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == RETRAIN_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged retraining review descriptor is missing")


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


def _outputs(
    numerator: int,
    urgency: float,
    threshold_met: int,
    decision_code: int,
) -> tuple[OutputValue, ...]:
    return (
        _count("numerator", numerator),
        OutputValue(
            output_id="urgency",
            scalar=ScalarValue(state="finite", value=urgency, unit="ratio"),
        ),
        _count("threshold_met", threshold_met),
        _count("decision", decision_code),
    )


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
