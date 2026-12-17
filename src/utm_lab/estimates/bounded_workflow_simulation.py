"""Simulate one four-stage workflow on a logical clock.

C16-A03 and Code 16.1.py, pp. 376–377, supply the stage order. The logical
clock, pre-stage deadline check, pre-execution budget check, and failure
and accounting rules are supplementary. Each call keeps its own state.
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
from utm_lab.contracts.units import WORKFLOW_EXPERIMENT_ID

_DEADLINE = "deadline_ticks"
_BUDGET = "execution_budget"
_COST = "execution_cost"
_STAGES = "stages"
_COUNT = "stage_count"
_ROW_KEYS = ("duration_ticks", "success")
_NAMES = ("planning", "retrieval", "execution", "validation")
_STAGE_COUNT = 4
_LIMIT = 10_000
_COMPLETED = "completed"
_ESCALATED = "escalated"
_STAGE_FAILED = "stage_failed"
_VALIDATION_FAILED = "validation_failed"
_DEADLINE_REASON = "deadline_exceeded"
_BUDGET_REASON = "budget_exceeded"
_SUCCEEDED = "succeeded"
_NO_FAILURE = "no_failure"
_STATUS_CODE = {_COMPLETED: 1, _ESCALATED: 2, _STAGE_FAILED: 3, _VALIDATION_FAILED: 4}
_OUTCOME_CODE = {_SUCCEEDED: 1, _STAGE_FAILED: 2, _VALIDATION_FAILED: 3}


class WorkflowSimulation(BaseModel):
    """One fresh in-memory trace with budget accounting."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: StrictStr
    status_code: StrictInt
    elapsed_ticks: StrictInt
    spent_budget: StrictInt
    remaining_budget: StrictInt
    failure_stage: StrictStr | None
    failure_reason: StrictStr | None
    trace: tuple[tuple[StrictStr, StrictInt, StrictInt, StrictStr], ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_bounded_workflow(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every budget and stage fixture before a lease."""
    unknown = set(supplied) - {_DEADLINE, _BUDGET, _COST, _STAGES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    deadline = _integer(supplied.get(_DEADLINE, _MISSING), _DEADLINE, allow_token=False)
    budget = _integer(supplied.get(_BUDGET, _MISSING), _BUDGET, allow_token=False)
    cost = _integer(supplied.get(_COST, _MISSING), _COST, allow_token=False)
    stages = _stages(supplied.get(_STAGES, _MISSING))
    _declared_count(supplied, len(stages))
    return _checked(
        experiment,
        {
            _DEADLINE: deadline,
            _BUDGET: budget,
            _COST: cost,
            _STAGES: [_row_text(row) for row in stages],
            _COUNT: len(stages),
        },
    )


def estimate_bounded_workflow(raw: Mapping[str, Any] | None = None) -> WorkflowSimulation:
    """Resolve one fixture, then simulate it on a fresh logical clock."""
    experiment = _descriptor()
    resolved = resolve_bounded_workflow(experiment, {} if raw is None else raw)
    return evaluate_bounded_workflow(resolved)


def evaluate_bounded_workflow(resolved: Mapping[str, Any]) -> WorkflowSimulation:
    """Simulate a fixture that has already passed validation."""
    deadline = resolved[_DEADLINE]
    budget = resolved[_BUDGET]
    cost = resolved[_COST]
    durations = tuple(_resolved_row(row) for row in resolved[_STAGES])
    elapsed = 0
    spent = 0
    trace: list[tuple[str, int, int, str]] = []
    failure_stage: str | None = None
    failure_reason: str | None = None
    status = _COMPLETED
    for name, (duration, success) in zip(_NAMES, durations, strict=True):
        if elapsed + duration > deadline:
            status = _ESCALATED
            failure_stage = name
            failure_reason = _DEADLINE_REASON
            break
        if name == "execution" and cost > budget - spent:
            status = _ESCALATED
            failure_stage = name
            failure_reason = _BUDGET_REASON
            break
        start = elapsed
        elapsed += duration
        if name == "execution":
            spent = cost
        if success:
            trace.append((name, start, elapsed, _SUCCEEDED))
            continue
        outcome = _VALIDATION_FAILED if name == "validation" else _STAGE_FAILED
        trace.append((name, start, elapsed, outcome))
        status = outcome
        failure_stage = name
        failure_reason = outcome
        break
    remaining = budget - spent
    evidence = workflow_evidence(
        status,
        elapsed,
        spent,
        remaining,
        failure_stage,
        failure_reason,
        tuple(trace),
    )
    return WorkflowSimulation(
        status=status,
        status_code=_STATUS_CODE[status],
        elapsed_ticks=elapsed,
        spent_budget=spent,
        remaining_budget=remaining,
        failure_stage=failure_stage,
        failure_reason=failure_reason,
        trace=tuple(trace),
        evidence=evidence,
        outputs=_outputs(status, elapsed, spent, remaining, tuple(trace), failure_stage, failure_reason),
    )


def workflow_evidence(
    status: str,
    elapsed: int,
    spent: int,
    remaining: int,
    failure_stage: str | None,
    failure_reason: str | None,
    trace: tuple[tuple[str, int, int, str], ...],
) -> str:
    """Join the terminal status with each admitted stage interval."""
    body = ",".join(f"{name}:{start}:{end}:{outcome}" for name, start, end, outcome in trace)
    stage = "" if failure_stage is None else failure_stage
    reason = "" if failure_reason is None else failure_reason
    return f"{status}|{elapsed}|{spent}|{remaining}|{stage}|{reason}|{body}"


class _Missing:
    pass


_MISSING = _Missing()


def _stages(value: Any) -> tuple[tuple[int, bool], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "stages is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "stages rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "stages requires a list")
    if len(value) != _STAGE_COUNT:
        raise ContractViolation("INVALID_PARAMETER", "stages requires four rows")
    return tuple(_stage(item) for item in value)


def _stage(value: Any) -> tuple[int, bool]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "stages contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"stages.{missing} is required")
        return _fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise ContractViolation("INVALID_PARAMETER", "stages rows require two fields")
    return _fields(
        {"duration_ticks": value[0], "success": value[1]},
        allow_token=True,
    )


def _fields(value: Mapping[str, Any], allow_token: bool) -> tuple[int, bool]:
    return (
        _integer(value["duration_ticks"], "duration_ticks", allow_token),
        _flag(value["success"], allow_token),
    )


def _row_text(row: tuple[int, bool]) -> list[str]:
    duration, success = row
    return [str(duration), "true" if success else "false"]


def _resolved_row(row: Sequence[Any]) -> tuple[int, bool]:
    return _fields({"duration_ticks": row[0], "success": row[1]}, allow_token=True)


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
    if number < 0 or number > _LIMIT:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return number


def _canonical(value: Any) -> int | None:
    if type(value) is not str or value == "" or not value.isdigit() or str(int(value)) != value:
        return None
    return int(value)


def _flag(value: Any, allow_token: bool) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "success rejects explicit null")
    if type(value) is bool:
        return value
    if allow_token and value in {"true", "false"}:
        return value == "true"
    raise ContractViolation("INVALID_PARAMETER", "success requires a bool")


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "stage_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "stage_count requires an int")
    if value != count:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "stage_count does not match the supplied stages",
        )


def _outputs(
    status: str,
    elapsed: int,
    spent: int,
    remaining: int,
    trace: tuple[tuple[str, int, int, str], ...],
    failure_stage: str | None,
    failure_reason: str | None,
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (
            ScalarValue(state="finite", value=start, unit="tick"),
            ScalarValue(state="finite", value=end, unit="tick"),
            ScalarValue(state="finite", value=_OUTCOME_CODE[outcome], unit="count"),
        )
        for _name, start, end, outcome in trace
    )
    stage_reason = _NO_FAILURE if failure_stage is None else failure_stage
    reason_code = _NO_FAILURE if failure_reason is None else failure_reason
    return (
        OutputValue(
            output_id="status",
            scalar=ScalarValue(state="finite", value=_STATUS_CODE[status], unit="count"),
        ),
        OutputValue(
            output_id="elapsed_ticks",
            scalar=ScalarValue(state="finite", value=elapsed, unit="tick"),
        ),
        OutputValue(
            output_id="spent_budget",
            scalar=ScalarValue(state="finite", value=spent, unit="count"),
        ),
        OutputValue(
            output_id="remaining_budget",
            scalar=ScalarValue(state="finite", value=remaining, unit="count"),
        ),
        OutputValue(
            output_id="trace",
            table=TablePayload(
                column_ids=("start_tick", "end_tick", "outcome"),
                columns=(
                    ColumnSpec(column_id="start_tick", value_type="int", unit="tick"),
                    ColumnSpec(column_id="end_tick", value_type="int", unit="tick"),
                    ColumnSpec(column_id="outcome", value_type="int", unit="count"),
                ),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_STAGE_COUNT,
            ),
        ),
        _absent("failure_stage", stage_reason),
        _absent("failure_reason", reason_code),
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
        if experiment.experiment_id == WORKFLOW_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged workflow simulation descriptor is missing")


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
