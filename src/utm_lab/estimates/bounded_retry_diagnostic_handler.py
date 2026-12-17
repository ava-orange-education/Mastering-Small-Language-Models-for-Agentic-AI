"""Thin Mode A handler for the bounded retry diagnostic."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import BOUNDED_EXPERIMENT_ID
from utm_lab.estimates.bounded_retry_diagnostic import (
    _EVIDENCE,
    _OK,
    _PERMANENT,
    _RETRYABLE,
    _STOP_CODES,
    BoundedRetryResult,
    estimate_bounded_retry,
    evidence_verified,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "trace",
    "attempts",
    "retries_dispatched",
    "remaining_budget",
    "goal_verified",
    "stop_reason",
    "mock_invocations",
)


class BoundedRetryHandler:
    """Run one fresh retry script and check the trace against the rules."""

    def __init__(self) -> None:
        self.calls = 0
        self.mock_calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_bounded_retry(context.resolved_request.parameters)
        self.mock_calls += estimate.mock_invocations
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: BoundedRetryResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "ordered trace integrity, script alignment, attempt and retry counts, "
        "budget conservation, verified goal evidence, retry-limit enforcement, "
        "and stop-reason consistency hold"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != BOUNDED_EXPERIMENT_ID:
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
                    expected_summary=summary,
                    actual_summary=summary if complete else "the retry outputs failed validation",
                    reason=None if complete else "the retry outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: BoundedRetryResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.stop_reason not in _STOP_CODES:
        return False
    if estimate.attempts != len(estimate.trace) or estimate.mock_invocations != estimate.attempts:
        return False
    if estimate.retries_dispatched != max(0, estimate.attempts - 1):
        return False
    if estimate.remaining_budget + estimate.attempts != estimate.budget:
        return False
    if not _trace_holds(estimate):
        return False
    return _stop_holds(estimate) and _outputs_match(estimate)


def _trace_holds(estimate: BoundedRetryResult) -> bool:
    remaining = estimate.budget
    for index, step in enumerate(estimate.trace, start=1):
        if step.attempt != index or step.outcome != estimate.outcomes[index - 1]:
            return False
        if step.consumed != 1 or step.retry is not (index > 1):
            return False
        remaining -= 1
        if step.remaining_budget != remaining:
            return False
        if step.outcome == _OK:
            if not evidence_verified(step.outcome, step.evidence) or step.evidence != _EVIDENCE:
                return False
        elif step.evidence is not None or step.outcome not in {_RETRYABLE, _PERMANENT}:
            return False
    return remaining == estimate.remaining_budget


def _stop_holds(estimate: BoundedRetryResult) -> bool:
    last = estimate.trace[-1] if estimate.trace else None
    verified = last is not None and evidence_verified(last.outcome, last.evidence)
    if estimate.stop_reason == "goal_verified":
        return estimate.goal_verified and verified
    if estimate.goal_verified or verified:
        return False
    if estimate.stop_reason == "permanent_error":
        return last is not None and last.outcome == _PERMANENT
    if estimate.stop_reason == "retry_limit":
        return (
            last is not None
            and last.outcome == _RETRYABLE
            and estimate.attempts == 1 + estimate.max_retries
        )
    if last is not None and last.outcome == _PERMANENT:
        return False
    if last is not None and last.outcome == _RETRYABLE and estimate.attempts == 1 + estimate.max_retries:
        return False
    if estimate.stop_reason == "step_limit":
        return estimate.attempts == estimate.max_steps
    if estimate.stop_reason == "budget_exhausted":
        return estimate.remaining_budget == 0 and estimate.attempts < estimate.max_steps
    if estimate.stop_reason == "script_exhausted":
        return (
            estimate.attempts == len(estimate.outcomes)
            and estimate.attempts < estimate.max_steps
            and estimate.remaining_budget > 0
        )
    return False


def _outputs_match(estimate: BoundedRetryResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    trace = outputs["trace"].table
    if trace is None or len(trace.rows) != len(estimate.trace):
        return False
    for row, step in zip(trace.rows, estimate.trace, strict=True):
        if row[0].value != step.attempt or row[1].value != _code(step.outcome):
            return False
        if step.evidence is None:
            if row[2].state != "unavailable" or row[2].value is not None:
                return False
        elif row[2].state != "finite" or row[2].value != step.evidence:
            return False
        if row[3].value != (1 if step.retry else 0) or row[4].value != 1:
            return False
        if row[5].value != step.remaining_budget:
            return False
    return (
        _scalar(outputs["attempts"].scalar, estimate.attempts)
        and _scalar(outputs["retries_dispatched"].scalar, estimate.retries_dispatched)
        and _scalar(outputs["remaining_budget"].scalar, estimate.remaining_budget)
        and _scalar(outputs["goal_verified"].scalar, 1 if estimate.goal_verified else 0)
        and _scalar(outputs["stop_reason"].scalar, _STOP_CODES[estimate.stop_reason])
        and _scalar(outputs["mock_invocations"].scalar, estimate.mock_invocations)
    )


def _code(outcome: str) -> int:
    if outcome == _OK:
        return 1
    if outcome == _RETRYABLE:
        return 2
    return 3


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
