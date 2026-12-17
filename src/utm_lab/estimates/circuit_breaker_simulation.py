"""Deterministic circuit-breaker simulation over one scripted request sequence.

C12-A08 and Chapter 12 section 5, pp. 290-292, are the public references.
The consecutive-failure threshold, logical cooldown, and single-probe behavior
are supplementary. One fixed in-memory read-only mock supplies dispatched outcomes.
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
from utm_lab.contracts.units import CIRCUIT_BREAKER_EXPERIMENT_ID

_CLOSED = "closed"
_OPEN = "open"
_HALF = "half_open"
_FAST = "fail_fast"
_PROBE = "probe"
_OK = "ok"
_TIMEOUT = "timeout"
_OUTCOMES = frozenset({_OK, _TIMEOUT})
_MAX_THRESHOLD = 4
_MAX_COOLDOWN = 8
_MAX_REQUESTS = 6
_MAX_TICK = 12
_MAX_REOPEN = 16
_TABLE_ROW_LIMIT = 64
_RAW_KEYS = ("failure_threshold", "cooldown_ticks", "requests")
_RESOLVED_KEYS = (
    "failure_threshold",
    "cooldown_ticks",
    "request_ticks",
    "request_outcomes",
)
_STATE_CODES = {_CLOSED: 0, _OPEN: 1, _HALF: 2}
_ADMISSION_CODES = {_CLOSED: 0, _FAST: 1, _PROBE: 2}
_OUTCOME_CODES = {_OK: 1, _TIMEOUT: 2}


class CircuitEvent(BaseModel):
    """One request, including a fail-fast row that leaves its script unused."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tick: StrictInt
    before_state: StrictStr
    after_state: StrictStr
    admission: StrictStr
    dispatched: StrictInt
    observed: StrictStr | None = None


class CircuitBreakerResult(BaseModel):
    """Trace, dispatch counters, and the state after the last request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    failure_threshold: StrictInt
    cooldown_ticks: StrictInt
    requests: tuple[tuple[int, str], ...]
    trace: tuple[CircuitEvent, ...]
    dispatch_count: StrictInt
    fail_fast_count: StrictInt
    probe_count: StrictInt
    final_state: StrictStr
    mock_invocations: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_circuit_breaker(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the whole script and derived reopen bound before a lease."""
    _reject_unknown(supplied)
    threshold = _field(supplied, "failure_threshold", 1, _MAX_THRESHOLD)
    cooldown = _field(supplied, "cooldown_ticks", 1, _MAX_COOLDOWN)
    pairs = _supplied_pairs(supplied)
    if any(tick + cooldown > _MAX_REOPEN for tick, _ignored in pairs):
        raise ContractViolation("INVALID_PARAMETER", "reopen tick exceeds the declared bound")
    return _checked(
        experiment,
        {
            "failure_threshold": threshold,
            "cooldown_ticks": cooldown,
            "request_ticks": [tick for tick, _outcome in pairs],
            "request_outcomes": [outcome for _tick, outcome in pairs],
        },
    )


def estimate_circuit_breaker(raw: Mapping[str, Any] | None = None) -> CircuitBreakerResult:
    """Resolve one script, then simulate its circuit from the closed state."""
    experiment = _descriptor()
    resolved = resolve_circuit_breaker(experiment, {} if raw is None else raw)
    pairs = tuple(zip(resolved["request_ticks"], resolved["request_outcomes"], strict=True))
    estimate = evaluate_circuit_breaker(
        resolved["failure_threshold"],
        resolved["cooldown_ticks"],
        pairs,
    )
    return estimate.model_copy(update={"outputs": _outputs(estimate)})


def evaluate_circuit_breaker(
    failure_threshold: int,
    cooldown_ticks: int,
    requests: tuple[tuple[int, str], ...],
) -> CircuitBreakerResult:
    """Dispatch closed calls, fail fast during cooldown, and probe once."""
    state = _CLOSED
    streak = 0
    reopen_at: int | None = None
    trace: list[CircuitEvent] = []
    dispatches = 0
    fail_fast = 0
    probes = 0
    for tick, outcome in requests:
        if state == _CLOSED:
            observed = read_scripted_outcome(outcome)
            dispatches += 1
            if observed == _OK:
                streak = 0
                after = _CLOSED
            else:
                streak += 1
                if streak >= failure_threshold:
                    after = _OPEN
                    state = _OPEN
                    reopen_at = tick + cooldown_ticks
                else:
                    after = _CLOSED
            trace.append(
                CircuitEvent(
                    tick=tick,
                    before_state=_CLOSED,
                    after_state=after,
                    admission=_CLOSED,
                    dispatched=1,
                    observed=observed,
                )
            )
            continue
        if reopen_at is not None and tick < reopen_at:
            fail_fast += 1
            trace.append(
                CircuitEvent(
                    tick=tick,
                    before_state=_OPEN,
                    after_state=_OPEN,
                    admission=_FAST,
                    dispatched=0,
                    observed=None,
                )
            )
            continue
        observed = read_scripted_outcome(outcome)
        dispatches += 1
        probes += 1
        if observed == _OK:
            after = _CLOSED
            state = _CLOSED
            streak = 0
            reopen_at = None
        else:
            after = _OPEN
            state = _OPEN
            streak = failure_threshold
            reopen_at = tick + cooldown_ticks
        trace.append(
            CircuitEvent(
                tick=tick,
                before_state=_HALF,
                after_state=after,
                admission=_PROBE,
                dispatched=1,
                observed=observed,
            )
        )
    return CircuitBreakerResult(
        failure_threshold=failure_threshold,
        cooldown_ticks=cooldown_ticks,
        requests=tuple(requests),
        trace=tuple(trace),
        dispatch_count=dispatches,
        fail_fast_count=fail_fast,
        probe_count=probes,
        final_state=state,
        mock_invocations=dispatches,
        outputs=(),
    )


def read_scripted_outcome(outcome: str) -> str:
    """Return one fixed scripted outcome without mutating the script."""
    if outcome not in _OUTCOMES:
        raise ContractViolation("INVALID_PARAMETER", "request outcome is not allowed")
    return outcome


def _reject_unknown(supplied: Mapping[str, Any]) -> None:
    keys = set(supplied)
    if "requests" in keys:
        allowed = set(_RAW_KEYS)
    elif "request_ticks" in keys or "request_outcomes" in keys:
        allowed = set(_RESOLVED_KEYS)
    else:
        allowed = set(_RAW_KEYS)
    if keys - allowed:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")


def _supplied_pairs(supplied: Mapping[str, Any]) -> tuple[tuple[int, str], ...]:
    if "requests" in supplied:
        return _pairs(supplied.get("requests", None), present=True)
    if "request_ticks" in supplied or "request_outcomes" in supplied:
        return _aligned(supplied)
    raise ContractViolation("INVALID_PARAMETER", "requests is required")


def _aligned(supplied: Mapping[str, Any]) -> tuple[tuple[int, str], ...]:
    if "request_ticks" not in supplied or "request_outcomes" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "requests is required")
    ticks = supplied["request_ticks"]
    outcomes = supplied["request_outcomes"]
    if not isinstance(ticks, (list, tuple)) or not isinstance(outcomes, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "requests requires a list")
    if len(ticks) != len(outcomes):
        raise ContractViolation("INVALID_PARAMETER", "requests must contain pairs")
    return _pairs([[tick, outcome] for tick, outcome in zip(ticks, outcomes, strict=True)], present=True)


def _pairs(value: Any, *, present: bool) -> tuple[tuple[int, str], ...]:
    if not present:
        raise ContractViolation("INVALID_PARAMETER", "requests is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "requests rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "requests requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "requests must be nonempty")
    if len(value) > _MAX_REQUESTS:
        raise ContractViolation("INVALID_PARAMETER", "request count exceeds the declared bound")
    pairs: list[tuple[int, str]] = []
    previous: int | None = None
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ContractViolation("INVALID_PARAMETER", "requests must contain pairs")
        tick = _tick(row[0])
        outcome = _outcome(row[1])
        if previous is not None and tick <= previous:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "request ticks must be strictly increasing",
            )
        previous = tick
        pairs.append((tick, outcome))
    return tuple(pairs)


def _tick(value: Any) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "request tick rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "request tick requires an int")
    if value < 0 or value > _MAX_TICK:
        raise ContractViolation("INVALID_PARAMETER", "request tick is outside the declared range")
    return value


def _outcome(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "request outcome rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "request outcome requires a string")
    if value not in _OUTCOMES:
        raise ContractViolation("INVALID_PARAMETER", "request outcome is not allowed")
    return value


def _field(supplied: Mapping[str, Any], key: str, low: int, high: int) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < low or value > high:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the declared range")
    return value


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CIRCUIT_BREAKER_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged circuit breaker descriptor is missing")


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


def _outputs(estimate: CircuitBreakerResult) -> tuple[OutputValue, ...]:
    return (
        _trace_table(estimate.trace),
        _count("dispatch_count", estimate.dispatch_count),
        _count("fail_fast_count", estimate.fail_fast_count),
        _count("probe_count", estimate.probe_count),
        _count("final_state", _STATE_CODES[estimate.final_state]),
    )


def _trace_table(trace: tuple[CircuitEvent, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=event.tick, unit="tick"),
            ScalarValue(state="finite", value=_STATE_CODES[event.before_state], unit="count"),
            ScalarValue(state="finite", value=_STATE_CODES[event.after_state], unit="count"),
            ScalarValue(state="finite", value=_ADMISSION_CODES[event.admission], unit="count"),
            ScalarValue(state="finite", value=event.dispatched, unit="count"),
            _outcome_cell(event.observed),
        )
        for event in trace
    )
    return OutputValue(
        output_id="trace",
        table=TablePayload(
            column_ids=("tick", "before_state", "after_state", "admission", "dispatched", "outcome"),
            columns=(
                ColumnSpec(column_id="tick", value_type="int", unit="tick"),
                ColumnSpec(column_id="before_state", value_type="int", unit="count"),
                ColumnSpec(column_id="after_state", value_type="int", unit="count"),
                ColumnSpec(column_id="admission", value_type="int", unit="count"),
                ColumnSpec(column_id="dispatched", value_type="int", unit="count"),
                ColumnSpec(column_id="outcome", value_type="tagged_scalar", unit="count"),
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )


def _outcome_cell(observed: str | None) -> ScalarValue:
    if observed is None:
        return ScalarValue(state="unavailable", reason_code="not_dispatched", unit="count")
    return ScalarValue(state="finite", value=_OUTCOME_CODES[observed], unit="count")


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
