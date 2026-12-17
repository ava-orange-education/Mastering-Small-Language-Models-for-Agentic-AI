"""Simulated canary promotion over an ordered evidence prefix.

C13-A05, p. 309, and C13-A10 with Figure 13.6, p. 317, are the public
references. The staged evidence contract, decision codes, and
rollback-readiness fixture are supplementary. Every decision is simulated.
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
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import CANARY_EXPERIMENT_ID

_STAGES = (
    "validate_data",
    "test_code",
    "evaluate_model",
    "build_artifact",
    "validate_final_build",
    "authorize_canary",
    "deploy_canary",
    "verify_canary",
)
_ID_MAX = 16
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
)
_BASELINE = "baseline_id"
_CANDIDATE = "candidate_id"
_READY = "baseline_rollback_ready"
_EVIDENCE = "evidence"
_COUNT = "evidence_count"
_ROW_KEYS = ("stage", "build_id", "passed")
_PROMOTION = "simulated_promotion"
_ROLLBACK = "simulated_rollback"
_HOLD = "simulated_hold"
_DECISION_CODE = {_PROMOTION: 1, _ROLLBACK: 2, _HOLD: 3}


class CanaryPromotion(BaseModel):
    """Ordered stages, the blocking stage, and the simulated decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evaluated_stages: tuple[StrictStr, ...]
    blocking_stage: StrictStr
    decision: StrictStr
    decision_code: StrictInt
    selected_build: StrictStr
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_canary_promotion(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate build ids and the ordered evidence prefix before a lease."""
    unknown = set(supplied) - {_BASELINE, _CANDIDATE, _READY, _EVIDENCE, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    baseline = _identifier(supplied, _BASELINE)
    candidate = _identifier(supplied, _CANDIDATE)
    if baseline == candidate:
        raise ContractViolation("INVALID_PARAMETER", "baseline_id and candidate_id must differ")
    ready = _flag(supplied)
    rows = _rows(supplied.get(_EVIDENCE, _MISSING))
    _count(supplied, len(rows))
    return _checked(
        experiment,
        {
            _BASELINE: baseline,
            _CANDIDATE: candidate,
            _READY: ready,
            _EVIDENCE: [
                [stage, build, "true" if passed else "false"] for stage, build, passed in rows
            ],
            _COUNT: len(rows),
        },
    )


def estimate_canary_promotion(raw: Mapping[str, Any] | None = None) -> CanaryPromotion:
    """Resolve one simulated canary, then walk its evidence prefix."""
    experiment = _descriptor()
    resolved = resolve_canary_promotion(experiment, {} if raw is None else raw)
    return evaluate_canary_promotion(resolved)


def evaluate_canary_promotion(resolved: Mapping[str, Any]) -> CanaryPromotion:
    """Simulate a prefix that has already passed validation."""
    rows = tuple((row[0], row[1], row[2] == "true") for row in resolved[_EVIDENCE])
    evaluated: list[str] = []
    for stage, build, passed in rows:
        evaluated.append(stage)
        if build != resolved[_CANDIDATE]:
            return _result(evaluated, stage, _HOLD, "")
        if passed:
            continue
        rollback = (
            stage == "verify_canary"
            and resolved[_READY] is True
            and len(evaluated) == len(_STAGES)
        )
        if rollback:
            return _result(evaluated, stage, _ROLLBACK, resolved[_BASELINE])
        return _result(evaluated, stage, _HOLD, "")
    if len(rows) < len(_STAGES):
        return _result(evaluated, _STAGES[len(rows)], _HOLD, "")
    return _result(evaluated, "", _PROMOTION, resolved[_CANDIDATE])


def canary_evidence(
    evaluated: tuple[str, ...],
    blocking: str,
    decision: str,
    selected_build: str,
) -> str:
    """Join the simulated decision, selected build, and stage names."""
    return "|".join((decision, selected_build, ",".join(evaluated), blocking))


class _Missing:
    pass


_MISSING = _Missing()


def _identifier(supplied: Mapping[str, Any], key: str) -> str:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{key} must be 1 to 16 characters from A-Za-z0-9._-",
        )
    return value


def _flag(supplied: Mapping[str, Any]) -> bool:
    if _READY not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "baseline_rollback_ready is required")
    value = supplied[_READY]
    if value is None:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "baseline_rollback_ready rejects explicit null",
        )
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", "baseline_rollback_ready requires a bool")
    return value


def _rows(value: Any) -> tuple[tuple[str, str, bool], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "evidence is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "evidence rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "evidence requires a list")
    if len(value) > len(_STAGES):
        raise ContractViolation("INVALID_PARAMETER", "evidence exceeds its bound")
    parsed = tuple(_row(item) for item in value)
    seen: set[str] = set()
    for stage, _build, _passed in parsed:
        if stage in seen:
            raise ContractViolation("INVALID_PARAMETER", "duplicate stage")
        seen.add(stage)
    expected = _STAGES[: len(parsed)]
    if tuple(stage for stage, _build, _passed in parsed) != expected:
        raise ContractViolation("INVALID_PARAMETER", "evidence is out of order")
    return parsed


def _row(value: Any) -> tuple[str, str, bool]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "evidence contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"evidence.{missing} is required")
        stage, build, passed = value["stage"], value["build_id"], value["passed"]
    elif isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "evidence rows require three fields")
    else:
        stage, build, passed = value
    return _stage(stage), _build(build), _passed(passed)


def _stage(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "stage rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "stage requires a string")
    if value not in _STAGES:
        raise ContractViolation("INVALID_PARAMETER", "unknown stage")
    return value


def _build(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "build_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "build_id requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "build_id must be 1 to 16 characters from A-Za-z0-9._-",
        )
    return value


def _passed(value: Any) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "passed rejects explicit null")
    if type(value) is bool:
        return value
    if value in {"true", "false"}:
        return value == "true"
    raise ContractViolation("INVALID_PARAMETER", "passed requires a bool")


def _count(supplied: Mapping[str, Any], actual: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "evidence_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "evidence_count requires an int")
    if value != actual:
        raise ContractViolation("INVALID_PARAMETER", "evidence_count is outside the declared range")


def _result(
    evaluated: list[str],
    blocking: str,
    decision: str,
    selected_build: str,
) -> CanaryPromotion:
    stages = tuple(evaluated)
    evidence = canary_evidence(stages, blocking, decision, selected_build)
    blocking_code = 0 if blocking == "" else _STAGES.index(blocking) + 1
    return CanaryPromotion(
        evaluated_stages=stages,
        blocking_stage=blocking,
        decision=decision,
        decision_code=_DECISION_CODE[decision],
        selected_build=selected_build,
        evidence=evidence,
        outputs=(
            _count_output("evaluated_count", len(stages)),
            _count_output("blocking_stage", blocking_code),
            _count_output("decision", _DECISION_CODE[decision]),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CANARY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged canary promotion descriptor is missing")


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


def _count_output(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
