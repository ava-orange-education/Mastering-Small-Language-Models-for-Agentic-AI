"""Synthetic release-acceptance gates for one supplied workload profile.

C13-M02 and Figure 13.2, p. 306, clarification PC-306, and the exercise on
p. 321 are the public references. The fixed metric contract, inclusive
comparisons, and decision codes are supplementary.
"""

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
from utm_lab.contracts.units import ACCEPTANCE_EXPERIMENT_ID

_BPS_MAX = 10_000
_METRIC_MAX = 1_000_000
_GATES = (
    ("quality", "quality_bps", "minimum_quality_bps", "ge", _BPS_MAX),
    ("latency", "latency_ms", "maximum_latency_ms", "le", _METRIC_MAX),
    ("memory", "memory_mib", "maximum_memory_mib", "le", _METRIC_MAX),
    ("reliability", "reliability_bps", "minimum_reliability_bps", "ge", _BPS_MAX),
    ("cost", "cost_micro", "maximum_cost_micro", "le", _METRIC_MAX),
)
_POLICY = "policy_passed"
_FIELDS = (
    "quality_bps",
    "minimum_quality_bps",
    "latency_ms",
    "maximum_latency_ms",
    "memory_mib",
    "maximum_memory_mib",
    "reliability_bps",
    "minimum_reliability_bps",
    "cost_micro",
    "maximum_cost_micro",
    "policy_passed",
)
_PASS = "pass"
_FAIL = "fail"
_ELIGIBLE = "eligible_for_review"
_BLOCKED = "blocked"
_DECISION_CODE = {_ELIGIBLE: 1, _BLOCKED: 2}
_GATE_CODE = {_PASS: 1, _FAIL: 2}


class ReleaseAcceptance(BaseModel):
    """Ordered gate results, failed gate ids, and the review decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gates: tuple[StrictStr, ...]
    failed_ids: tuple[StrictStr, ...]
    failed_count: StrictInt
    decision: StrictStr
    decision_code: StrictInt
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_release_acceptance(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the supplied measurements and thresholds before a lease."""
    unknown = set(supplied) - set(_FIELDS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    values = {key: _value(supplied, key) for key in _FIELDS}
    return _checked(experiment, values)


def estimate_release_acceptance(raw: Mapping[str, Any] | None = None) -> ReleaseAcceptance:
    """Resolve one candidate, then evaluate the six gates in order."""
    experiment = _descriptor()
    resolved = resolve_release_acceptance(experiment, {} if raw is None else raw)
    return evaluate_release_acceptance(resolved)


def evaluate_release_acceptance(resolved: Mapping[str, Any]) -> ReleaseAcceptance:
    """Judge a candidate that has already passed validation."""
    statuses: list[str] = []
    failed: list[str] = []
    for gate, measured_key, limit_key, comparison, _ceiling in _GATES:
        holds = _compare(resolved[measured_key], resolved[limit_key], comparison)
        statuses.append(_PASS if holds else _FAIL)
        if not holds:
            failed.append(gate)
    policy_holds = resolved[_POLICY] is True
    statuses.append(_PASS if policy_holds else _FAIL)
    if not policy_holds:
        failed.append("policy")
    decision = _ELIGIBLE if not failed else _BLOCKED
    gate_statuses = tuple(statuses)
    failed_ids = tuple(failed)
    return ReleaseAcceptance(
        gates=gate_statuses,
        failed_ids=failed_ids,
        failed_count=len(failed_ids),
        decision=decision,
        decision_code=_DECISION_CODE[decision],
        evidence=acceptance_evidence(gate_statuses, failed_ids),
        outputs=_outputs(gate_statuses, len(failed_ids), _DECISION_CODE[decision]),
    )


def acceptance_evidence(gates: tuple[str, ...], failed_ids: tuple[str, ...]) -> str:
    """Join ordered gate statuses and failed ids without extra fields."""
    names = tuple(gate for gate, *_rest in _GATES) + ("policy",)
    body = ",".join(f"{name}={status}" for name, status in zip(names, gates, strict=True))
    return f"{body}|{','.join(failed_ids)}"


def _value(supplied: Mapping[str, Any], key: str) -> int | bool:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if key == _POLICY:
        return _flag(value)
    return _point(value, key)


def _point(value: Any, key: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    ceiling = _BPS_MAX if key.endswith("_bps") else _METRIC_MAX
    if value < 0 or value > ceiling:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the declared range")
    return value


def _flag(value: Any) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "policy_passed rejects explicit null")
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", "policy_passed requires a bool")
    return value


def _compare(measured: int, limit: int, comparison: str) -> bool:
    if comparison == "ge":
        return measured >= limit
    return measured <= limit


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == ACCEPTANCE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged release acceptance descriptor is missing")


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
    gates: tuple[str, ...],
    failed_count: int,
    decision_code: int,
) -> tuple[OutputValue, ...]:
    names = tuple(gate for gate, *_rest in _GATES) + ("policy",)
    coded = [_count(name, _GATE_CODE[status]) for name, status in zip(names, gates, strict=True)]
    return (*coded, _count("failed_count", failed_count), _count("decision", decision_code))


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
