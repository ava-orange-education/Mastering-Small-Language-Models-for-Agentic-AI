"""Bounded retry diagnostic over one fixed, read-only mock tool.

Each dispatch consumes the next scripted outcome and one budget unit. An ok
outcome returns predetermined evidence, which the host verifies independently.
Retryable errors may continue until the retry limit. A terminal outcome stops
before the next dispatch guards.

Chapter 8 section 2, pp. 191-195, including C08-W01, C08-A02, and C08-M02, is
the public reference. The retry rules are supplemental extensions.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import BOUNDED_EXPERIMENT_ID, BOUNDED_PARAMETER_KEYS

_OK = "ok"
_RETRYABLE = "retryable_error"
_PERMANENT = "permanent_error"
_OUTCOMES = (_OK, _RETRYABLE, _PERMANENT)
_EVIDENCE = 7
_MAX_SCRIPT = 4
_MAX_STEPS = 4
_MAX_BUDGET = 4
_MAX_RETRIES = 2
_MAX_WORK = 15
_MAX_TRACE = 19
_MAX_SERIAL = 23
_TABLE_ROW_LIMIT = 64
_OUTCOME_CODES = {_OK: 1, _RETRYABLE: 2, _PERMANENT: 3}
_STOP_CODES = {
    "goal_verified": 1,
    "permanent_error": 2,
    "retry_limit": 3,
    "step_limit": 4,
    "budget_exhausted": 5,
    "script_exhausted": 6,
}
_RECORDED_ASSUMPTIONS = (
    "Chapter 8 section 2, pp. 191-195, includes C08-W01, C08-A02, and C08-M02.",
    "The retry rules are supplemental extensions of that public reference.",
    "One fixed mock tool consumes the next scripted outcome. An ok result returns evidence 7.",
    "Guards before dispatch are step_limit, then budget_exhausted, then script_exhausted.",
    "Verified ok, permanent_error, and retry_limit stop before the next dispatch guards.",
    "retries_dispatched = max(0, attempts-1). Each dispatch costs one budget unit.",
    "Outcome codes are 1 ok, 2 retryable_error, 3 permanent_error. Stop codes are 1 through 6 in the reason order above.",
    (
        "Bounds: script 4; step cap 4; budget 4; retries 2; "
        "work 2*script + steps + budget + retries at most 15; "
        "trace cells 3*script + steps + 2*budget at most 19; "
        "serialized cells 4*script + 2*steps + budget at most 23."
    ),
)


class AttemptStep(BaseModel):
    """One actual dispatch and the budget left after it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempt: StrictInt
    outcome: StrictStr
    evidence: StrictInt | None = None
    retry: StrictBool
    consumed: StrictInt
    remaining_budget: StrictInt


class BoundedRetryResult(BaseModel):
    """Attempt trace, counters, goal verification, and one stop reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outcomes: tuple[str, ...]
    max_steps: StrictInt
    budget: StrictInt
    max_retries: StrictInt
    trace: tuple[AttemptStep, ...]
    attempts: StrictInt
    retries_dispatched: StrictInt
    remaining_budget: StrictInt
    goal_verified: StrictBool
    stop_reason: StrictStr
    mock_invocations: StrictInt
    outputs: tuple[OutputValue, ...]


def execute_mock(outcome: str) -> int | None:
    """Return predetermined evidence for ok, and no evidence for an error."""
    if outcome == _OK:
        return _EVIDENCE
    return None


def evidence_verified(outcome: str, evidence: int | None) -> bool:
    """Accept only the predetermined evidence from an ok dispatch."""
    return outcome == _OK and evidence == _EVIDENCE


def resolve_bounded_retry(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the script and limits before any mock dispatch."""
    unknown = set(supplied) - set(BOUNDED_PARAMETER_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    outcomes = _outcomes(supplied)
    max_steps = _cap(supplied, "max_steps", _MAX_STEPS, "step cap exceeds the declared bound")
    budget = _cap(supplied, "budget", _MAX_BUDGET, "budget exceeds the declared bound")
    max_retries = _cap(supplied, "max_retries", _MAX_RETRIES, "retry count exceeds the declared bound")
    _resource_bounds(len(outcomes), max_steps, budget, max_retries)
    return _checked(
        experiment,
        {
            "outcomes": outcomes,
            "max_steps": max_steps,
            "budget": budget,
            "max_retries": max_retries,
        },
    )


def estimate_bounded_retry(raw: Mapping[str, Any] | None = None) -> BoundedRetryResult:
    """Validate a retry request, then run one fresh script."""
    experiment = _descriptor()
    resolved = resolve_bounded_retry(experiment, {} if raw is None else raw)
    return _estimate(resolved)


def _estimate(resolved: Mapping[str, Any]) -> BoundedRetryResult:
    simulated = _simulate(
        resolved["outcomes"],
        resolved["max_steps"],
        resolved["budget"],
        resolved["max_retries"],
    )
    return BoundedRetryResult(
        outcomes=resolved["outcomes"],
        max_steps=resolved["max_steps"],
        budget=resolved["budget"],
        max_retries=resolved["max_retries"],
        trace=simulated[0],
        attempts=simulated[1],
        retries_dispatched=simulated[2],
        remaining_budget=simulated[3],
        goal_verified=simulated[4],
        stop_reason=simulated[5],
        mock_invocations=simulated[6],
        outputs=_outputs(*simulated),
    )


def _simulate(
    outcomes: Sequence[str],
    max_steps: int,
    budget: int,
    max_retries: int,
) -> tuple[Any, ...]:
    trace: list[AttemptStep] = []
    attempts = 0
    remaining = budget
    position = 0
    invocations = 0
    while True:
        if attempts >= max_steps:
            return _finish(trace, attempts, remaining, False, "step_limit", invocations)
        if remaining == 0:
            return _finish(trace, attempts, remaining, False, "budget_exhausted", invocations)
        if position >= len(outcomes):
            return _finish(trace, attempts, remaining, False, "script_exhausted", invocations)
        outcome = outcomes[position]
        attempts += 1
        position += 1
        remaining -= 1
        invocations += 1
        evidence = execute_mock(outcome)
        verified = evidence_verified(outcome, evidence)
        trace.append(
            AttemptStep(
                attempt=attempts,
                outcome=outcome,
                evidence=evidence,
                retry=attempts > 1,
                consumed=1,
                remaining_budget=remaining,
            )
        )
        if verified:
            return _finish(trace, attempts, remaining, True, "goal_verified", invocations)
        if outcome == _PERMANENT:
            return _finish(trace, attempts, remaining, False, "permanent_error", invocations)
        if outcome == _RETRYABLE and attempts == 1 + max_retries:
            return _finish(trace, attempts, remaining, False, "retry_limit", invocations)


def _finish(
    trace: Sequence[AttemptStep],
    attempts: int,
    remaining: int,
    goal_verified: bool,
    stop_reason: str,
    invocations: int,
) -> tuple[Any, ...]:
    return (
        tuple(trace),
        attempts,
        max(0, attempts - 1),
        remaining,
        goal_verified,
        stop_reason,
        invocations,
    )


def _resource_bounds(script: int, max_steps: int, budget: int, max_retries: int) -> None:
    if 2 * script + max_steps + budget + max_retries > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "retry work exceeds the declared bound")
    if 3 * script + max_steps + 2 * budget > _MAX_TRACE:
        raise ContractViolation("INVALID_PARAMETER", "trace size exceeds the declared bound")
    if 4 * script + 2 * max_steps + budget > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized retry output exceeds the declared bound",
        )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == BOUNDED_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged bounded retry descriptor is missing")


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


def _outcomes(supplied: Mapping[str, Any]) -> tuple[str, ...]:
    if "outcomes" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "outcomes is required")
    value = supplied["outcomes"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "outcomes rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "outcomes requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "outcomes must be a nonempty sequence")
    if len(value) > _MAX_SCRIPT:
        raise ContractViolation("INVALID_PARAMETER", "script length exceeds the declared bound")
    parsed: list[str] = []
    for item in value:
        if item is None:
            raise ContractViolation("INVALID_PARAMETER", "outcomes rejects explicit null")
        if type(item) is not str:
            raise ContractViolation("INVALID_PARAMETER", "outcomes contains a non-string")
        if item not in _OUTCOMES:
            raise ContractViolation("INVALID_PARAMETER", "outcomes contains an unknown outcome")
        parsed.append(item)
    return tuple(parsed)


def _cap(supplied: Mapping[str, Any], key: str, cap: int, over_message: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a negative value")
    if value > cap:
        raise ContractViolation("INVALID_PARAMETER", over_message)
    return value


def _outputs(
    trace: Sequence[AttemptStep],
    attempts: int,
    retries_dispatched: int,
    remaining_budget: int,
    goal_verified: bool,
    stop_reason: str,
    mock_invocations: int,
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (
            ScalarValue(state="finite", value=step.attempt, unit="count"),
            ScalarValue(state="finite", value=_OUTCOME_CODES[step.outcome], unit="count"),
            _evidence_cell(step.evidence),
            ScalarValue(state="finite", value=1 if step.retry else 0, unit="count"),
            ScalarValue(state="finite", value=step.consumed, unit="count"),
            ScalarValue(state="finite", value=step.remaining_budget, unit="count"),
        )
        for step in trace
    )
    return (
        _table(rows),
        _count("attempts", attempts),
        _count("retries_dispatched", retries_dispatched),
        _count("remaining_budget", remaining_budget),
        _count("goal_verified", 1 if goal_verified else 0),
        _count("stop_reason", _STOP_CODES[stop_reason]),
        _count("mock_invocations", mock_invocations),
    )


def _evidence_cell(evidence: int | None) -> ScalarValue:
    if evidence is None:
        return ScalarValue(state="unavailable", reason_code="not_verified", unit="value")
    return ScalarValue(state="finite", value=evidence, unit="value")


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _table(rows: tuple[tuple[ScalarValue, ...], ...]) -> OutputValue:
    column_ids = (
        "attempt",
        "outcome",
        "evidence",
        "retry",
        "consumed",
        "remaining_budget",
    )
    value_types = ("int", "int", "tagged_scalar", "int", "int", "int")
    return OutputValue(
        output_id="trace",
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
