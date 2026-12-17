"""Score plan compatibility and mandatory-constraint compliance for one fixture.

C17-M01, p. 402, is the public reference. Input caps, empty-trajectory
representation, and checkpoint bookkeeping are supplementary. The inputs
are observable fixture outcomes and do not decide task success.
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
from utm_lab.contracts.units import ADHERENCE_EXPERIMENT_ID

_REQUIRED = "required_checkpoint_ids"
_STEPS = "steps"
_CHECKPOINT_COUNT = "checkpoint_count"
_STEP_COUNT = "step_count"
_ROW_KEYS = ("step_id", "checkpoint_id", "compatible", "compliant")
_LIST_MAX = 8
_ID_MAX = 16
_ZERO = "zero_executed_steps"
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)


class PlanAdherence(BaseModel):
    """Ordered adherence terms, violations, and checkpoint coverage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    terms: tuple[StrictInt, ...]
    numerator: StrictInt
    denominator: StrictInt
    adherence: float | None
    violation_count: StrictInt
    coverage_complete: StrictInt
    covered_ids: tuple[StrictStr, ...]
    missing_ids: tuple[StrictStr, ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_plan_adherence(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every declared checkpoint and step before a lease."""
    unknown = set(supplied) - {_REQUIRED, _STEPS, _CHECKPOINT_COUNT, _STEP_COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    required = _required(supplied.get(_REQUIRED, _MISSING))
    steps = _steps(supplied.get(_STEPS, _MISSING), required)
    _declared_count(supplied, _CHECKPOINT_COUNT, len(required))
    _declared_count(supplied, _STEP_COUNT, len(steps))
    return _checked(
        experiment,
        {
            _REQUIRED: list(required),
            _STEPS: [_row_text(row) for row in steps],
            _CHECKPOINT_COUNT: len(required),
            _STEP_COUNT: len(steps),
        },
    )


def estimate_plan_adherence(raw: Mapping[str, Any] | None = None) -> PlanAdherence:
    """Resolve one trajectory, then score its fixture assessments."""
    experiment = _descriptor()
    resolved = resolve_plan_adherence(experiment, {} if raw is None else raw)
    return evaluate_plan_adherence(resolved)


def evaluate_plan_adherence(resolved: Mapping[str, Any]) -> PlanAdherence:
    """Score a trajectory that has already passed validation."""
    required = tuple(str(item) for item in resolved[_REQUIRED])
    steps = tuple(_resolved_step(row, set(required)) for row in resolved[_STEPS])
    terms = tuple(1 if compatible and compliant else 0 for _step, _checkpoint, compatible, compliant in steps)
    numerator = sum(terms)
    denominator = len(terms)
    adherence = None if denominator == 0 else numerator / denominator
    violations = sum(1 for _step, _checkpoint, _compatible, compliant in steps if not compliant)
    scored = {
        checkpoint
        for (_step, checkpoint, _compatible, _compliant), term in zip(steps, terms, strict=True)
        if checkpoint is not None and term == 1
    }
    covered = tuple(checkpoint for checkpoint in required if checkpoint in scored)
    missing = tuple(checkpoint for checkpoint in required if checkpoint not in scored)
    evidence = adherence_evidence(numerator, denominator, adherence, violations, covered, missing, terms)
    return PlanAdherence(
        terms=terms,
        numerator=numerator,
        denominator=denominator,
        adherence=adherence,
        violation_count=violations,
        coverage_complete=1 if not missing else 0,
        covered_ids=covered,
        missing_ids=missing,
        evidence=evidence,
        outputs=_outputs(terms, numerator, denominator, adherence, violations, covered, missing),
    )


def adherence_evidence(
    numerator: int,
    denominator: int,
    adherence: float | None,
    violations: int,
    covered: tuple[str, ...],
    missing: tuple[str, ...],
    terms: tuple[int, ...],
) -> str:
    """Join the ratio, violations, and checkpoint ids in declaration order."""
    shown = _ZERO if adherence is None else str(adherence)
    body = ",".join(str(term) for term in terms)
    return (
        f"{numerator}/{denominator}|{shown}|{violations}|{1 if not missing else 0}|"
        f"{','.join(covered)}|{','.join(missing)}|{body}"
    )


class _Missing:
    pass


_MISSING = _Missing()


def _required(value: Any) -> tuple[str, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "required_checkpoint_ids is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "required_checkpoint_ids rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "required_checkpoint_ids requires a list")
    if len(value) > _LIST_MAX:
        raise ContractViolation("INVALID_PARAMETER", "required_checkpoint_ids exceeds its bound")
    parsed = tuple(_identifier(item, "checkpoint_id") for item in value)
    if len(parsed) != len(set(parsed)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate checkpoint id")
    return parsed


def _steps(value: Any, required: tuple[str, ...]) -> tuple[tuple[str, str | None, bool, bool], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "steps is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "steps rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "steps requires a list")
    if len(value) > _LIST_MAX:
        raise ContractViolation("INVALID_PARAMETER", "steps exceeds its bound")
    declared = set(required)
    parsed = tuple(_step(item, declared, allow_token=False) for item in value)
    ids = [step_id for step_id, *_rest in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate step id")
    return parsed


def _step(value: Any, declared: set[str], allow_token: bool) -> tuple[str, str | None, bool, bool]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "steps contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"steps.{missing} is required")
        return _fields(value, declared, allow_token)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 4:
        raise ContractViolation("INVALID_PARAMETER", "steps rows require four fields")
    return _fields(
        {
            "step_id": value[0],
            "checkpoint_id": value[1],
            "compatible": value[2],
            "compliant": value[3],
        },
        declared,
        allow_token=True,
    )


def _fields(
    value: Mapping[str, Any],
    declared: set[str],
    allow_token: bool,
) -> tuple[str, str | None, bool, bool]:
    return (
        _identifier(value["step_id"], "step_id"),
        _checkpoint(value["checkpoint_id"], declared, allow_token),
        _flag(value["compatible"], "compatible", allow_token),
        _flag(value["compliant"], "compliant", allow_token),
    )


def _row_text(row: tuple[str, str | None, bool, bool]) -> list[str]:
    step_id, checkpoint, compatible, compliant = row
    return [
        step_id,
        "" if checkpoint is None else checkpoint,
        "true" if compatible else "false",
        "true" if compliant else "false",
    ]


def _resolved_step(row: Sequence[Any], declared: set[str]) -> tuple[str, str | None, bool, bool]:
    return _fields(
        {
            "step_id": row[0],
            "checkpoint_id": row[1],
            "compatible": row[2],
            "compliant": row[3],
        },
        declared,
        allow_token=True,
    )


def _checkpoint(value: Any, declared: set[str], allow_token: bool) -> str | None:
    if value is None or (allow_token and value == ""):
        return None
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "checkpoint_id requires a string or null")
    if value not in declared:
        raise ContractViolation("INVALID_PARAMETER", "checkpoint_id is not a declared checkpoint")
    return value


def _flag(value: Any, name: str, allow_token: bool) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is bool:
        return value
    if allow_token and value in {"true", "false"}:
        return value == "true"
    raise ContractViolation("INVALID_PARAMETER", f"{name} requires a bool")


def _identifier(value: Any, name: str) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{name} must be 1 to 16 characters from A-Za-z0-9_-",
        )
    return value


def _declared_count(supplied: Mapping[str, Any], key: str, count: int) -> None:
    if key not in supplied:
        return
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", f"{key} does not match the supplied rows")


def _outputs(
    terms: tuple[int, ...],
    numerator: int,
    denominator: int,
    adherence: float | None,
    violations: int,
    covered: tuple[str, ...],
    missing: tuple[str, ...],
) -> tuple[OutputValue, ...]:
    if adherence is None:
        score = ScalarValue(state="unavailable", reason_code=_ZERO, unit="ratio")
    else:
        score = ScalarValue(state="finite", value=adherence, unit="ratio")
    term_rows = tuple((ScalarValue(state="finite", value=term, unit="count"),) for term in terms)
    return (
        OutputValue(
            output_id="numerator",
            scalar=ScalarValue(state="finite", value=numerator, unit="count"),
        ),
        OutputValue(
            output_id="denominator",
            scalar=ScalarValue(state="finite", value=denominator, unit="count"),
        ),
        OutputValue(
            output_id="adherence",
            table=TablePayload(
                column_ids=("adherence",),
                columns=(ColumnSpec(column_id="adherence", value_type="tagged_scalar", unit="ratio"),),
                rows=((score,),),
                total_count=1,
                truncated=False,
                row_limit=1,
            ),
        ),
        OutputValue(
            output_id="terms",
            table=TablePayload(
                column_ids=("term",),
                columns=(ColumnSpec(column_id="term", value_type="int", unit="count"),),
                rows=term_rows,
                total_count=len(term_rows),
                truncated=False,
                row_limit=_LIST_MAX,
            ),
        ),
        OutputValue(
            output_id="violation_count",
            scalar=ScalarValue(state="finite", value=violations, unit="count"),
        ),
        OutputValue(
            output_id="coverage_complete",
            scalar=ScalarValue(state="finite", value=1 if not missing else 0, unit="count"),
        ),
        OutputValue(
            output_id="covered_count",
            scalar=ScalarValue(state="finite", value=len(covered), unit="count"),
        ),
        OutputValue(
            output_id="missing_count",
            scalar=ScalarValue(state="finite", value=len(missing), unit="count"),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == ADHERENCE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged plan adherence descriptor is missing")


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
