"""Redacted tool-step trace for one fixed in-memory mock.

C10-A14 and Code 10.6.py, p. 244, are the public references. The deterministic
clock, failure trace, and result validation are supplementary. Argument values
stay inside the mock and are replaced by one redaction marker.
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
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import REDACTED_EXPERIMENT_ID

TOOL_NAME = "ledger_lookup"
ARGUMENT_NAMES = ("account_ref", "token")
REDACTION_MARKER = "redacted"
ACCOUNT_SENTINEL = "sentinel-acct-91f3"
TOKEN_SENTINEL = "sentinel-token-c4e8"
OBSERVATION_SENTINEL = "sentinel-obs-77ab"
EXCEPTION_SENTINEL = "sentinel-exc-raw-22d1"
_VERIFIED = "admitted_valid_result"
_VERIFIED_OUTCOME = "verified"
_REJECTED = "validation_rejected"
_ERROR = "execution_error"
_INVALID = "invalid_result"
_SCENARIOS = (_VERIFIED, _REJECTED, _ERROR, _INVALID)
_VALIDATION = "validation"
_EXECUTION = "execution"
_RESULT = "result_validation"
_ADMITTED = "admitted"
_REJECTED_STATUS = "rejected"
_NOT_RUN = "not_run"
_DISPATCHED = "dispatched"
_FAILED = "failed"
_VERIFIED_STATUS = "verified"
_NONE = "none"
_ARGUMENT = "argument_rejected"
_EXECUTION_FAILED = "execution_failed"
_OBSERVATION = "observation_rejected"
_OBSERVATION_VALUE = 1
_MAX_CLOCK = 1000
_MAX_WORK = 24
_MAX_TRACE = 6
_MAX_SERIAL = 28
_TABLE_ROW_LIMIT = 64
_STAGE_CODES = {_VALIDATION: 1, _EXECUTION: 2, _RESULT: 3}
_STATUS_CODES = {
    _ADMITTED: 1,
    _REJECTED_STATUS: 2,
    _NOT_RUN: 3,
    _DISPATCHED: 4,
    _FAILED: 5,
    _VERIFIED_STATUS: 6,
}
_REASON_CODES = {_NONE: 0, _ARGUMENT: 1, _EXECUTION_FAILED: 2, _OBSERVATION: 3}
_OUTCOME_CODES = {_REJECTED: 1, _VERIFIED_OUTCOME: 2, _ERROR: 3, _INVALID: 4}
_ARGUMENT_CODES = {ARGUMENT_NAMES[0]: 1, ARGUMENT_NAMES[1]: 2}
_SUPPLIED_KEYS = ("scenario", "start_ms", "end_ms")


class _ToolFailure(Exception):
    """Internal execution failure. Its text is never committed."""


class TraceStage(BaseModel):
    """One validation, execution, or result-validation stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: StrictStr
    status: StrictStr
    reason: StrictStr


class RedactedArgument(BaseModel):
    """One fixed argument name with its value replaced."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: StrictStr
    value: StrictStr


class RedactedToolStepResult(BaseModel):
    """Redacted arguments, stage trace, and exact synthetic elapsed time."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario: StrictStr
    start_ms: StrictInt
    end_ms: StrictInt
    tool_name: StrictStr
    arguments: tuple[RedactedArgument, ...]
    stages: tuple[TraceStage, ...]
    validation_status: StrictStr
    execution_status: StrictStr
    dispatch_count: StrictInt
    elapsed_ms: StrictInt
    outcome: StrictStr
    reason: StrictStr
    observation: int | None = None
    mock_invocations: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_redacted_tool_step(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the scenario and synthetic clock before handler work."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    scenario = _scenario(supplied)
    start_ms = _clock(supplied, "start_ms")
    end_ms = _clock(supplied, "end_ms")
    if end_ms < start_ms:
        raise ContractViolation("INVALID_PARAMETER", "clock readings are reversed")
    _resource_bounds(scenario, start_ms, end_ms)
    return _checked(
        experiment,
        {"scenario": scenario, "start_ms": start_ms, "end_ms": end_ms},
    )


def estimate_redacted_tool_step(
    raw: Mapping[str, Any] | None = None,
) -> RedactedToolStepResult:
    """Run one fresh redacted tool-step diagnostic."""
    experiment = _descriptor()
    resolved = resolve_redacted_tool_step(experiment, {} if raw is None else raw)
    return _run(resolved)


def execute_tool(scenario: str) -> object:
    """Dispatch the fixed mock once for an admitted scenario."""
    if scenario == _VERIFIED:
        return _OBSERVATION_VALUE
    if scenario == _ERROR:
        _sealed(EXCEPTION_SENTINEL)
        raise _ToolFailure()
    if scenario == _INVALID:
        return OBSERVATION_SENTINEL
    raise ContractViolation("OUTPUT_CONTRACT", "the tool scenario is not dispatchable")


def _run(resolved: Mapping[str, Any]) -> RedactedToolStepResult:
    scenario = resolved["scenario"]
    elapsed = resolved["end_ms"] - resolved["start_ms"]
    redacted = _redacted_arguments()
    if not _arguments_admitted(scenario):
        return _finish(
            resolved,
            elapsed,
            (
                _stage(_VALIDATION, _REJECTED_STATUS, _ARGUMENT),
                _stage(_EXECUTION, _NOT_RUN, _NONE),
                _stage(_RESULT, _NOT_RUN, _NONE),
            ),
            _REJECTED,
            _ARGUMENT,
            0,
            None,
            redacted,
        )
    try:
        raw = execute_tool(scenario)
    except _ToolFailure:
        return _finish(
            resolved,
            elapsed,
            (
                _stage(_VALIDATION, _ADMITTED, _NONE),
                _stage(_EXECUTION, _FAILED, _EXECUTION_FAILED),
                _stage(_RESULT, _NOT_RUN, _NONE),
            ),
            _ERROR,
            _EXECUTION_FAILED,
            1,
            None,
            redacted,
        )
    if type(raw) is int and raw == _OBSERVATION_VALUE:
        return _finish(
            resolved,
            elapsed,
            (
                _stage(_VALIDATION, _ADMITTED, _NONE),
                _stage(_EXECUTION, _DISPATCHED, _NONE),
                _stage(_RESULT, _VERIFIED_STATUS, _NONE),
            ),
            _VERIFIED_OUTCOME,
            _NONE,
            1,
            raw,
            redacted,
        )
    return _finish(
        resolved,
        elapsed,
        (
            _stage(_VALIDATION, _ADMITTED, _NONE),
            _stage(_EXECUTION, _DISPATCHED, _NONE),
            _stage(_RESULT, _REJECTED_STATUS, _OBSERVATION),
        ),
        _INVALID,
        _OBSERVATION,
        1,
        None,
        redacted,
    )


def _sealed(text: str) -> None:
    if text == "":
        raise _ToolFailure()


def _arguments_admitted(scenario: str) -> bool:
    internal = {ARGUMENT_NAMES[0]: ACCOUNT_SENTINEL, ARGUMENT_NAMES[1]: TOKEN_SENTINEL}
    if scenario == _REJECTED:
        return False
    return (
        internal[ARGUMENT_NAMES[0]] == ACCOUNT_SENTINEL
        and internal[ARGUMENT_NAMES[1]] == TOKEN_SENTINEL
    )


def _redacted_arguments() -> tuple[RedactedArgument, ...]:
    return tuple(RedactedArgument(name=name, value=REDACTION_MARKER) for name in ARGUMENT_NAMES)


def _finish(
    resolved: Mapping[str, Any],
    elapsed: int,
    stages: tuple[TraceStage, ...],
    outcome: str,
    reason: str,
    dispatches: int,
    observation: int | None,
    arguments: tuple[RedactedArgument, ...],
) -> RedactedToolStepResult:
    validation = stages[0]
    execution = stages[1]
    return RedactedToolStepResult(
        scenario=resolved["scenario"],
        start_ms=resolved["start_ms"],
        end_ms=resolved["end_ms"],
        tool_name=TOOL_NAME,
        arguments=arguments,
        stages=stages,
        validation_status=validation.status,
        execution_status=execution.status,
        dispatch_count=dispatches,
        elapsed_ms=elapsed,
        outcome=outcome,
        reason=reason,
        observation=observation,
        mock_invocations=dispatches,
        outputs=_outputs(stages, arguments, dispatches, elapsed, outcome, observation),
    )


def _stage(stage: str, status: str, reason: str) -> TraceStage:
    return TraceStage(stage=stage, status=status, reason=reason)


def _resource_bounds(scenario: str, start_ms: int, end_ms: int) -> None:
    if len(scenario) + len(str(start_ms)) > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "arithmetic work exceeds the declared bound")
    if len(str(end_ms)) + len(str(start_ms)) > _MAX_TRACE:
        raise ContractViolation("INVALID_PARAMETER", "trace size exceeds the declared bound")
    if len(scenario) + (end_ms - start_ms) > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized trace output exceeds the declared bound",
        )


def _scenario(supplied: Mapping[str, Any]) -> str:
    if "scenario" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "scenario is required")
    value = supplied["scenario"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "scenario rejects explicit null")
    if type(value) is not str or value not in _SCENARIOS:
        raise ContractViolation("INVALID_PARAMETER", "scenario is not an allowed selector")
    return value


def _clock(supplied: Mapping[str, Any], key: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", "clock reading must be nonnegative")
    if value > _MAX_CLOCK:
        raise ContractViolation("INVALID_PARAMETER", "clock reading exceeds the declared bound")
    return value


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == REDACTED_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged redacted tool step descriptor is missing")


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
    stages: tuple[TraceStage, ...],
    arguments: tuple[RedactedArgument, ...],
    dispatches: int,
    elapsed: int,
    outcome: str,
    observation: int | None,
) -> tuple[OutputValue, ...]:
    outputs: list[OutputValue] = [
        _count("tool_code", 1),
        _argument_table(arguments),
        _stage_table(stages),
        _count("dispatch_count", dispatches),
        _count("elapsed_ms", elapsed),
        _count("outcome", _OUTCOME_CODES[outcome]),
    ]
    if observation is not None:
        outputs.append(_count("observation", observation))
    return tuple(outputs)


def _argument_table(arguments: tuple[RedactedArgument, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=_ARGUMENT_CODES[item.name], unit="count"),
            ScalarValue(state="unavailable", reason_code=item.value, unit="value"),
        )
        for item in arguments
    )
    return _table("arguments", ("argument", "value"), ("int", "tagged_scalar"), rows)


def _stage_table(stages: tuple[TraceStage, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=_STAGE_CODES[stage.stage], unit="count"),
            ScalarValue(state="finite", value=_STATUS_CODES[stage.status], unit="count"),
            ScalarValue(state="finite", value=_REASON_CODES[stage.reason], unit="count"),
        )
        for stage in stages
    )
    return _table("trace", ("stage", "status", "reason"), ("int", "int", "int"), rows)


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


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
