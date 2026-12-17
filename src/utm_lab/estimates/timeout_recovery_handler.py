"""Thin Mode A handler for bounded timeout recovery."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import RECOVERY_EXPERIMENT_ID
from utm_lab.estimates.timeout_recovery import (
    _AGE,
    _BUDGET_OUTCOME,
    _CACHE_SCORE,
    _CONDITION_CODES,
    _DECISION_CODES,
    _DIRECT,
    _DIRECT_SCORE,
    _ELIGIBLE,
    _FACT_CODES,
    _FAIL,
    _FAILURE_CODES,
    _FALLBACK,
    _FIXTURE_CODES,
    _HOLD,
    _INELIGIBLE,
    _INVALID,
    _KEY,
    _NOT_CONSULTED,
    _ORIGIN_CACHE,
    _ORIGIN_CODES,
    _ORIGIN_DIRECT,
    _ORIGIN_NONE,
    _OUTCOME_CODES,
    _PRESENT,
    _REUSE,
    _SKIP,
    _SOURCE,
    _STOP_ATTEMPTS,
    _STOP_BUDGET,
    _STOP_CODES,
    _STOP_INITIAL,
    _STOP_INVALID,
    _STOP_SCRIPT,
    _STOP_SUCCESS,
    _SUCCESS,
    _TIMEOUT,
    _UNRESOLVED,
    TimeoutRecoveryResult,
    estimate_timeout_recovery,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "trace",
    "limits",
    "eligibility",
    "call_count",
    "retry_count",
    "remaining_budget",
    "outcome",
    "observation_origin",
    "cache_decision",
)
_SUMMARY = (
    "attempt order, actual invocation counts, budget conservation, timeout-only retries, "
    "cache eligibility, terminal outcome, score presence, and observation origin hold"
)


class TimeoutRecoveryHandler:
    """Run one recovery diagnostic and check the attempt evidence."""

    def __init__(self) -> None:
        self.calls = 0
        self.mock_calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_timeout_recovery(context.resolved_request.parameters)
        self.mock_calls += estimate.mock_invocations
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: TimeoutRecoveryResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != RECOVERY_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the recovery outputs failed validation",
                    reason=None if complete else "the recovery outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: TimeoutRecoveryResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.outcome not in _OUTCOME_CODES:
        return False
    if estimate.call_count != len(estimate.attempts) or estimate.mock_invocations != estimate.call_count:
        return False
    if estimate.call_count + estimate.remaining_budget != estimate.call_budget:
        return False
    expected_retries = 0 if estimate.call_count == 0 else estimate.call_count - 1
    if estimate.retry_count != expected_retries:
        return False
    if not _attempt_order(estimate):
        return False
    if not _terminal(estimate):
        return False
    return _outputs_match(estimate)


def _attempt_order(estimate: TimeoutRecoveryResult) -> bool:
    if estimate.call_count > len(estimate.response_script):
        return False
    fixtures = tuple(attempt.fixture for attempt in estimate.attempts)
    if fixtures != estimate.response_script[: estimate.call_count]:
        return False
    if estimate.call_count == 0:
        return estimate.attempts == ()
    prior = estimate.attempts[:-1]
    return not any(
        attempt.fixture != _TIMEOUT or attempt.observation is not None for attempt in prior
    )


def _terminal(estimate: TimeoutRecoveryResult) -> bool:
    if estimate.call_budget == 0:
        return _idle(estimate, _BUDGET_OUTCOME, _STOP_INITIAL)
    if estimate.outcome == _DIRECT:
        return _direct(estimate)
    if estimate.outcome == _INVALID:
        return _invalid(estimate)
    if estimate.outcome not in {_FALLBACK, _UNRESOLVED}:
        return False
    if estimate.call_count < 1 or any(attempt.fixture != _TIMEOUT for attempt in estimate.attempts):
        return False
    if estimate.stop_reason != _stop_for(estimate):
        return False
    return _cache(estimate)


def _idle(estimate: TimeoutRecoveryResult, outcome: str, stop: str) -> bool:
    return (
        estimate.outcome == outcome
        and estimate.stop_reason == stop
        and estimate.call_count == 0
        and estimate.cache_decision == _NOT_CONSULTED
        and estimate.score is None
        and estimate.observation_origin == _ORIGIN_NONE
        and all(fact.status == _SKIP for fact in estimate.eligibility)
        and estimate.limits == (stop,)
    )


def _direct(estimate: TimeoutRecoveryResult) -> bool:
    last = estimate.attempts[-1]
    return (
        estimate.call_count >= 1
        and last.fixture == _SUCCESS
        and last.observation == _DIRECT_SCORE
        and estimate.score == _DIRECT_SCORE
        and estimate.observation_origin == _ORIGIN_DIRECT
        and estimate.stop_reason == _STOP_SUCCESS
        and estimate.cache_decision == _NOT_CONSULTED
        and all(fact.status == _SKIP for fact in estimate.eligibility)
        and estimate.limits == (_STOP_SUCCESS,)
        and _finite_unit(estimate.score)
    )


def _invalid(estimate: TimeoutRecoveryResult) -> bool:
    only = estimate.attempts[-1]
    return (
        estimate.call_count == 1
        and only.fixture == _INVALID
        and only.observation is None
        and estimate.score is None
        and estimate.observation_origin == _ORIGIN_NONE
        and estimate.stop_reason == _STOP_INVALID
        and estimate.cache_decision == _NOT_CONSULTED
        and all(fact.status == _SKIP for fact in estimate.eligibility)
        and estimate.limits == (_STOP_INVALID,)
    )


def _stop_for(estimate: TimeoutRecoveryResult) -> str:
    if estimate.call_count == len(estimate.response_script):
        return _STOP_SCRIPT
    if estimate.call_count >= estimate.max_attempts:
        return _STOP_ATTEMPTS
    if estimate.remaining_budget == 0:
        return _STOP_BUDGET
    return ""


def _cache(estimate: TimeoutRecoveryResult) -> bool:
    expected = _expected_facts(estimate)
    if tuple((fact.condition, fact.status) for fact in estimate.eligibility) != expected:
        return False
    eligible = all(status == _HOLD for _condition, status in expected)
    if eligible:
        return (
            estimate.outcome == _FALLBACK
            and estimate.cache_decision == _ELIGIBLE
            and estimate.score == _CACHE_SCORE
            and estimate.observation_origin == _ORIGIN_CACHE
            and estimate.limits == (estimate.stop_reason,)
            and _finite_unit(estimate.score)
        )
    failures = tuple(condition for condition, status in expected if status == _FAIL)
    return (
        estimate.outcome == _UNRESOLVED
        and estimate.cache_decision == _INELIGIBLE
        and estimate.score is None
        and estimate.observation_origin == _ORIGIN_NONE
        and estimate.limits == (estimate.stop_reason, *failures)
    )


def _expected_facts(estimate: TimeoutRecoveryResult) -> tuple[tuple[str, str], ...]:
    present = estimate.cache_key is not None
    reuse = _HOLD if estimate.allow_cache_reuse else _FAIL
    entry = _HOLD if present else _FAIL
    if not present:
        return (
            (_REUSE, reuse),
            (_PRESENT, entry),
            (_KEY, _SKIP),
            (_SOURCE, _SKIP),
            (_AGE, _SKIP),
        )
    key = _HOLD if estimate.cache_key == estimate.request_key else _FAIL
    source = _HOLD if estimate.cache_source == estimate.expected_source else _FAIL
    age = estimate.cache_age
    age_status = _HOLD if type(age) is int and 0 <= age <= estimate.allowed_cache_age else _FAIL
    return (
        (_REUSE, reuse),
        (_PRESENT, entry),
        (_KEY, key),
        (_SOURCE, source),
        (_AGE, age_status),
    )


def _finite_unit(score: float | None) -> bool:
    return type(score) is float and math.isfinite(score) and 0.0 <= score <= 1.0


def _outputs_match(estimate: TimeoutRecoveryResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    trace = outputs["trace"].table
    if trace is None or len(trace.rows) != estimate.call_count:
        return False
    for index, (row, attempt) in enumerate(zip(trace.rows, estimate.attempts, strict=True), start=1):
        if row[0].value != index or row[1].value != _FIXTURE_CODES[attempt.fixture]:
            return False
        if not _observation_matches(row[2], attempt.observation):
            return False
    if not _code_rows(outputs["limits"].table, tuple(_limit_code(name) for name in estimate.limits)):
        return False
    eligibility = outputs["eligibility"].table
    if eligibility is None or len(eligibility.rows) != len(estimate.eligibility):
        return False
    for row, fact in zip(eligibility.rows, estimate.eligibility, strict=True):
        if row[0].value != _CONDITION_CODES[fact.condition] or row[1].value != _FACT_CODES[fact.status]:
            return False
    matched = (
        _scalar(outputs["call_count"].scalar, estimate.call_count)
        and _scalar(outputs["retry_count"].scalar, estimate.retry_count)
        and _scalar(outputs["remaining_budget"].scalar, estimate.remaining_budget)
        and _scalar(outputs["outcome"].scalar, _OUTCOME_CODES[estimate.outcome])
        and _scalar(outputs["observation_origin"].scalar, _ORIGIN_CODES[estimate.observation_origin])
        and _scalar(outputs["cache_decision"].scalar, _DECISION_CODES[estimate.cache_decision])
    )
    if not matched:
        return False
    score = outputs.get("score")
    if estimate.score is None:
        return score is None
    return score is not None and score.scalar is not None and score.scalar.value == estimate.score


def _limit_code(name: str) -> int:
    if name in _STOP_CODES:
        return _STOP_CODES[name]
    return _FAILURE_CODES[name]


def _code_rows(table: object, codes: tuple[int, ...]) -> bool:
    if table is None or len(table.rows) != len(codes):
        return False
    return all(row[0].state == "finite" and row[0].value == code for row, code in zip(table.rows, codes, strict=True))


def _observation_matches(cell: object, observation: float | None) -> bool:
    if observation is None:
        return cell.state == "unavailable" and cell.value is None
    return cell.state == "finite" and cell.value == observation


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
