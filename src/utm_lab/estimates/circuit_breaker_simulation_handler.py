"""Thin Mode A handler for one deterministic circuit-breaker script."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import CIRCUIT_BREAKER_EXPERIMENT_ID
from utm_lab.estimates.circuit_breaker_simulation import (
    _CLOSED,
    _FAST,
    _HALF,
    _OK,
    _OPEN,
    _PROBE,
    _TIMEOUT,
    CircuitBreakerResult,
    estimate_circuit_breaker,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "trace",
    "dispatch_count",
    "fail_fast_count",
    "probe_count",
    "final_state",
)
_SUMMARY = (
    "closed-state dispatch, timeout streak reset, fail-fast cooldown, "
    "one half-open probe, and exact counters hold"
)
_FAIL = "the circuit breaker trace failed validation"


class CircuitBreakerHandler:
    """Simulate one scripted circuit and check its admission trace."""

    def __init__(self) -> None:
        self.calls = 0
        self.mock_calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_circuit_breaker(context.resolved_request.parameters)
        self.mock_calls += estimate.mock_invocations
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: CircuitBreakerResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != CIRCUIT_BREAKER_EXPERIMENT_ID:
            continue
        for declared in experiment.relevant_checks:
            if declared.scope != "per_run" or not declared.mandatory:
                continue
            evidence.append(
                CheckEvidence(
                    check_id=declared.check_id,
                    revision=declared.revision,
                    scope=declared.scope,
                    status="pass" if complete else "fail",
                    mandatory=True,
                    expected_summary=_SUMMARY,
                    actual_summary=_SUMMARY if complete else _FAIL,
                    reason=None if complete else _FAIL,
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: CircuitBreakerResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.mock_invocations != estimate.dispatch_count:
        return False
    if not _trace_holds(estimate):
        return False
    return _outputs_match(estimate)


def _trace_holds(estimate: CircuitBreakerResult) -> bool:
    state = _CLOSED
    streak = 0
    reopen_at: int | None = None
    dispatches = 0
    fail_fast = 0
    probes = 0
    if len(estimate.trace) != len(estimate.requests):
        return False
    for event, request in zip(estimate.trace, estimate.requests, strict=True):
        tick, outcome = request
        if event.tick != tick:
            return False
        if state == _CLOSED:
            if event.before_state != _CLOSED or event.admission != _CLOSED or event.dispatched != 1:
                return False
            if event.observed != outcome or outcome not in {_OK, _TIMEOUT}:
                return False
            dispatches += 1
            if event.observed == _OK:
                streak = 0
                if event.after_state != _CLOSED:
                    return False
            else:
                streak += 1
                if streak >= estimate.failure_threshold:
                    if event.after_state != _OPEN:
                        return False
                    state = _OPEN
                    reopen_at = tick + estimate.cooldown_ticks
                elif event.after_state != _CLOSED:
                    return False
            continue
        if reopen_at is not None and tick < reopen_at:
            if (
                event.before_state != _OPEN
                or event.after_state != _OPEN
                or event.admission != _FAST
                or event.dispatched != 0
                or event.observed is not None
            ):
                return False
            fail_fast += 1
            continue
        if (
            event.before_state != _HALF
            or event.admission != _PROBE
            or event.dispatched != 1
            or event.observed != outcome
            or outcome not in {_OK, _TIMEOUT}
        ):
            return False
        dispatches += 1
        probes += 1
        if event.observed == _OK:
            if event.after_state != _CLOSED:
                return False
            state = _CLOSED
            streak = 0
            reopen_at = None
        elif event.observed == _TIMEOUT:
            if event.after_state != _OPEN:
                return False
            state = _OPEN
            streak = estimate.failure_threshold
            reopen_at = tick + estimate.cooldown_ticks
        else:
            return False
    return (
        state == estimate.final_state
        and dispatches == estimate.dispatch_count
        and fail_fast == estimate.fail_fast_count
        and probes == estimate.probe_count
        and estimate.final_state in {_CLOSED, _OPEN}
    )


def _outputs_match(estimate: CircuitBreakerResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    trace = outputs["trace"].table
    if trace is None or len(trace.rows) != len(estimate.trace):
        return False
    if not all(_count(outputs[name].scalar, getattr(estimate, name)) for name in (
        "dispatch_count",
        "fail_fast_count",
        "probe_count",
    )):
        return False
    final = outputs["final_state"].scalar
    return _count(final, 0 if estimate.final_state == _CLOSED else 1)


def _count(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
