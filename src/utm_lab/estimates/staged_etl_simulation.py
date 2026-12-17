"""Stage one toy transformation, then commit or quarantine the fixture.

C16-A09, C16-A10, and Code 16.4.py, pp. 385–386, are the public references.
The toy transformation, fixture validation flags, bounds, and status
representation are supplementary. Staging is fresh and the source is unchanged.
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
from utm_lab.contracts.units import ETL_EXPERIMENT_ID

_SOURCE = "source_values"
_STEPS = "steps"
_FINAL = "final_check_passed"
_SOURCE_COUNT = "source_count"
_STEP_COUNT = "step_count"
_ROW_KEYS = ("step_id", "delta_units", "step_check_passed")
_SOURCE_MAX = 8
_STEP_MAX = 4
_VALUE_MAX = 100
_ID_MAX = 16
_COMMITTED = "committed"
_QUARANTINED = "quarantined"
_PASSED = "passed"
_FAILED = "failed"
_NOT_RUN = "not_run"
_STEP_FAILED = "step_validation_failed"
_FINAL_FAILED = "final_validation_failed"
_NONE = "no_failure"
_TRANSFORMED = "transformed"
_EMPTY = "no_transform_needed"
_STATUS_CODE = {_COMMITTED: 1, _QUARANTINED: 2}
_FINAL_CODE = {_PASSED: 1, _FAILED: 2, _NOT_RUN: 3}
_PATH_CODE = {_TRANSFORMED: 1, _EMPTY: 2}
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)


class StagedEtl(BaseModel):
    """One fresh staging result with ordered attempt evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: StrictStr
    status_code: StrictInt
    path: StrictStr
    final_state: StrictStr
    failure_reason: StrictStr | None
    failed_step: StrictStr | None
    validated_ids: tuple[StrictStr, ...]
    attempts: tuple[tuple[StrictStr, StrictStr], ...]
    committed_values: tuple[StrictInt, ...] | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_staged_etl(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every source value and step before a lease."""
    unknown = set(supplied) - {_SOURCE, _STEPS, _FINAL, _SOURCE_COUNT, _STEP_COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    source = _source(supplied.get(_SOURCE, _MISSING))
    steps = _steps(supplied.get(_STEPS, _MISSING))
    final = _flag(supplied.get(_FINAL, _MISSING), _FINAL, allow_token=False)
    _declared_count(supplied, _SOURCE_COUNT, len(source))
    _declared_count(supplied, _STEP_COUNT, len(steps))
    return _checked(
        experiment,
        {
            _SOURCE: list(source),
            _STEPS: [_row_text(row) for row in steps],
            _FINAL: final,
            _SOURCE_COUNT: len(source),
            _STEP_COUNT: len(steps),
        },
    )


def estimate_staged_etl(raw: Mapping[str, Any] | None = None) -> StagedEtl:
    """Resolve one fixture, then stage it in fresh memory."""
    experiment = _descriptor()
    resolved = resolve_staged_etl(experiment, {} if raw is None else raw)
    return evaluate_staged_etl(resolved)


def evaluate_staged_etl(resolved: Mapping[str, Any]) -> StagedEtl:
    """Commit or quarantine a fixture that has already passed validation."""
    staged = [int(value) for value in resolved[_SOURCE]]
    steps = tuple(_resolved_step(row) for row in resolved[_STEPS])
    attempts: list[tuple[str, str]] = []
    validated: list[str] = []
    for step_id, delta, passed in steps:
        if not passed:
            attempts.append((step_id, _FAILED))
            return _result(
                _QUARANTINED,
                _TRANSFORMED,
                _NOT_RUN,
                _STEP_FAILED,
                step_id,
                tuple(validated),
                tuple(attempts),
                None,
            )
        staged = [value + delta for value in staged]
        attempts.append((step_id, _PASSED))
        validated.append(step_id)
    path = _EMPTY if not steps else _TRANSFORMED
    if not resolved[_FINAL]:
        return _result(
            _QUARANTINED,
            path,
            _FAILED,
            _FINAL_FAILED,
            None,
            tuple(validated),
            tuple(attempts),
            None,
        )
    return _result(
        _COMMITTED,
        path,
        _PASSED,
        None,
        None,
        tuple(validated),
        tuple(attempts),
        tuple(staged),
    )


def etl_evidence(
    status: str,
    path: str,
    final_state: str,
    failure_reason: str | None,
    failed_step: str | None,
    validated_ids: tuple[str, ...],
    attempts: tuple[tuple[str, str], ...],
    committed: tuple[int, ...] | None,
) -> str:
    """Join the path, attempts, and committed values."""
    reason = "" if failure_reason is None else failure_reason
    failed = "" if failed_step is None else failed_step
    validated = ",".join(validated_ids)
    attempt_text = ",".join(f"{step_id}:{outcome}" for step_id, outcome in attempts)
    values = "" if committed is None else ",".join(str(value) for value in committed)
    return f"{status}|{path}|{final_state}|{reason}|{failed}|{validated}|{attempt_text}|{values}"


class _Missing:
    pass


_MISSING = _Missing()


def _source(value: Any) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "source_values is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "source_values rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "source_values requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "source_values requires a value")
    if len(value) > _SOURCE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "source_values exceeds its bound")
    return tuple(_integer(item, "source_values", allow_token=False) for item in value)


def _steps(value: Any) -> tuple[tuple[str, int, bool], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "steps is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "steps rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "steps requires a list")
    if len(value) > _STEP_MAX:
        raise ContractViolation("INVALID_PARAMETER", "steps exceeds its bound")
    parsed = tuple(_step(item) for item in value)
    ids = [step_id for step_id, *_rest in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate step id")
    return parsed


def _step(value: Any) -> tuple[str, int, bool]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "steps contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"steps.{missing} is required")
        return _fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "steps rows require three fields")
    return _fields(
        {"step_id": value[0], "delta_units": value[1], "step_check_passed": value[2]},
        allow_token=True,
    )


def _fields(value: Mapping[str, Any], allow_token: bool) -> tuple[str, int, bool]:
    return (
        _identifier(value["step_id"]),
        _integer(value["delta_units"], "delta_units", allow_token),
        _flag(value["step_check_passed"], "step_check_passed", allow_token),
    )


def _row_text(row: tuple[str, int, bool]) -> list[str]:
    step_id, delta, passed = row
    return [step_id, str(delta), "true" if passed else "false"]


def _resolved_step(row: Sequence[Any]) -> tuple[str, int, bool]:
    return _fields(
        {"step_id": row[0], "delta_units": row[1], "step_check_passed": row[2]},
        allow_token=True,
    )


def _result(
    status: str,
    path: str,
    final_state: str,
    failure_reason: str | None,
    failed_step: str | None,
    validated_ids: tuple[str, ...],
    attempts: tuple[tuple[str, str], ...],
    committed: tuple[int, ...] | None,
) -> StagedEtl:
    evidence = etl_evidence(
        status,
        path,
        final_state,
        failure_reason,
        failed_step,
        validated_ids,
        attempts,
        committed,
    )
    return StagedEtl(
        status=status,
        status_code=_STATUS_CODE[status],
        path=path,
        final_state=final_state,
        failure_reason=failure_reason,
        failed_step=failed_step,
        validated_ids=validated_ids,
        attempts=attempts,
        committed_values=committed,
        evidence=evidence,
        outputs=_outputs(
            status,
            path,
            final_state,
            failure_reason,
            failed_step,
            validated_ids,
            attempts,
            committed,
        ),
    )


def _integer(value: Any, name: str, allow_token: bool) -> int:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is int:
        number = value
    elif allow_token and _canonical(value) is not None:
        number = int(value)
    else:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if number < -_VALUE_MAX or number > _VALUE_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return number


def _canonical(value: Any) -> int | None:
    if type(value) is not str or value == "":
        return None
    body = value[1:] if value[0] == "-" else value
    if body == "" or not body.isdigit() or str(int(value)) != value:
        return None
    return int(value)


def _flag(value: Any, name: str, allow_token: bool) -> bool:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is bool:
        return value
    if allow_token and value in {"true", "false"}:
        return value == "true"
    raise ContractViolation("INVALID_PARAMETER", f"{name} requires a bool")


def _identifier(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "step_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "step_id requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "step_id must be 1 to 16 characters from A-Za-z0-9_-",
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
    status: str,
    path: str,
    final_state: str,
    failure_reason: str | None,
    failed_step: str | None,
    validated_ids: tuple[str, ...],
    attempts: tuple[tuple[str, str], ...],
    committed: tuple[int, ...] | None,
) -> tuple[OutputValue, ...]:
    attempt_rows = tuple(
        (ScalarValue(state="finite", value=1 if outcome == _PASSED else 0, unit="count"),)
        for _step_id, outcome in attempts
    )
    if committed is None:
        committed_rows = (
            (ScalarValue(state="unavailable", reason_code=failure_reason, unit="count"),),
        )
    else:
        committed_rows = tuple(
            (ScalarValue(state="finite", value=value, unit="count"),) for value in committed
        )
    return (
        OutputValue(
            output_id="status",
            scalar=ScalarValue(state="finite", value=_STATUS_CODE[status], unit="count"),
        ),
        OutputValue(
            output_id="path",
            scalar=ScalarValue(state="finite", value=_PATH_CODE[path], unit="count"),
        ),
        OutputValue(
            output_id="final_check",
            scalar=ScalarValue(state="finite", value=_FINAL_CODE[final_state], unit="count"),
        ),
        OutputValue(
            output_id="validated_count",
            scalar=ScalarValue(state="finite", value=len(validated_ids), unit="count"),
        ),
        OutputValue(
            output_id="attempts",
            table=TablePayload(
                column_ids=("passed",),
                columns=(ColumnSpec(column_id="passed", value_type="int", unit="count"),),
                rows=attempt_rows,
                total_count=len(attempt_rows),
                truncated=False,
                row_limit=_STEP_MAX,
            ),
        ),
        OutputValue(
            output_id="committed_values",
            table=TablePayload(
                column_ids=("value",),
                columns=(ColumnSpec(column_id="value", value_type="tagged_scalar", unit="count"),),
                rows=committed_rows,
                total_count=len(committed_rows),
                truncated=False,
                row_limit=_SOURCE_MAX,
            ),
        ),
        _absent("failure_reason", _NONE if failure_reason is None else failure_reason),
        _absent("failed_step", _NONE if failed_step is None else failed_step),
    )


def _absent(output_id: str, reason: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit="count"),),
            rows=((ScalarValue(state="unavailable", reason_code=reason, unit="count"),),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == ETL_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged staged ETL descriptor is missing")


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
