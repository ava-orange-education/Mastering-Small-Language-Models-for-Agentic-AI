"""Bounded timeout recovery for one read-only in-memory mock.

C10-A03, p. 233, C10-A07 and Code 10.2.json, p. 236, and the solved timeout
recovery exercise, p. 246, are the public references. Retry limits, cache
matching, and fixture inputs are supplementary. Each run starts from the
submitted script and cache metadata only.
"""

import math
from collections.abc import Mapping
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
from utm_lab.contracts.units import RECOVERY_EXPERIMENT_ID

_SUCCESS = "success"
_TIMEOUT = "timeout"
_INVALID = "invalid_response"
_FIXTURES = (_SUCCESS, _TIMEOUT, _INVALID)
_DIRECT = "direct_mock_success"
_FALLBACK = "cache_fallback"
_UNRESOLVED = "timeout_unresolved"
_BUDGET_OUTCOME = "budget_exhausted"
_ORIGIN_NONE = "none"
_ORIGIN_DIRECT = "direct_mock"
_ORIGIN_CACHE = "cache_fallback"
_NOT_CONSULTED = "not_consulted"
_ELIGIBLE = "eligible"
_INELIGIBLE = "ineligible"
_STOP_INITIAL = "initial_budget"
_STOP_SUCCESS = "success"
_STOP_INVALID = "invalid_response"
_STOP_ATTEMPTS = "attempt_cap"
_STOP_BUDGET = "budget"
_STOP_SCRIPT = "script_exhausted"
_HOLD = "holds"
_FAIL = "fails"
_SKIP = "not_evaluated"
_REUSE = "reuse_allowed"
_PRESENT = "entry_present"
_KEY = "key_match"
_SOURCE = "source_match"
_AGE = "age_within_bound"
_DIRECT_SCORE = 0.6
_CACHE_SCORE = 0.7
_MAX_SCRIPT = 2
_MAX_ATTEMPTS = 2
_MAX_BUDGET = 2
_MAX_KEY = 8
_MAX_AGE = 8
_MAX_WORK = 8
_MAX_TRACE = 8
_MAX_SERIAL = 24
_TABLE_ROW_LIMIT = 64
_FIXTURE_CODES = {_SUCCESS: 1, _TIMEOUT: 2, _INVALID: 3}
_OUTCOME_CODES = {
    _BUDGET_OUTCOME: 1,
    _DIRECT: 2,
    _INVALID: 3,
    _FALLBACK: 4,
    _UNRESOLVED: 5,
}
_ORIGIN_CODES = {_ORIGIN_NONE: 0, _ORIGIN_DIRECT: 1, _ORIGIN_CACHE: 2}
_DECISION_CODES = {_NOT_CONSULTED: 0, _ELIGIBLE: 1, _INELIGIBLE: 2}
_STOP_CODES = {
    _STOP_INITIAL: 1,
    _STOP_SUCCESS: 2,
    _STOP_INVALID: 3,
    _STOP_ATTEMPTS: 4,
    _STOP_BUDGET: 5,
    _STOP_SCRIPT: 6,
}
_CONDITION_CODES = {_REUSE: 1, _PRESENT: 2, _KEY: 3, _SOURCE: 4, _AGE: 5}
_FACT_CODES = {_HOLD: 1, _FAIL: 2, _SKIP: 3}
_FAILURE_CODES = {_REUSE: 7, _PRESENT: 8, _KEY: 9, _SOURCE: 10, _AGE: 11}
_CONDITIONS = (_REUSE, _PRESENT, _KEY, _SOURCE, _AGE)
_REQUIRED_KEYS = (
    "response_script",
    "max_attempts",
    "call_budget",
    "request_key",
    "expected_source",
    "allow_cache_reuse",
    "allowed_cache_age",
)
_CACHE_KEYS = ("cache_key", "cache_source", "cache_age")
_RECORDED_ASSUMPTIONS = (
    "C10-A03 is page 233. C10-A07 and Code 10.2.json are page 236. The solved timeout recovery exercise is page 246.",
    "Retry limits, cache matching rules, and fixture inputs are supplementary.",
    "Only a timeout may retry. Success and invalid responses stop immediately. A zero budget makes no call.",
    "Cache fallback requires permission, an entry, exact key and source, and an age from 0 through the allowed age.",
    "Direct success returns score 0.6. The cached score is 0.7.",
    (
        "Bounds: script 1 to 2; attempts 1 to 2; budget 0 to 2; identifiers 1 to 8; ages 0 to 8; "
        "work key+attempts+budget at most 8; trace source+script+attempts at most 8; "
        "serialized script characters+key at most 24."
    ),
)


class RecoveryAttempt(BaseModel):
    """One dispatched mock response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fixture: StrictStr
    observation: float | None = None


class EligibilityFact(BaseModel):
    """One cache condition after a terminal timeout, or an unevaluated mark."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    condition: StrictStr
    status: StrictStr


class TimeoutRecoveryResult(BaseModel):
    """Attempt trace, budget, cache decision, and admissible score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    response_script: tuple[str, ...]
    max_attempts: StrictInt
    call_budget: StrictInt
    request_key: StrictStr
    expected_source: StrictStr
    allow_cache_reuse: StrictBool
    allowed_cache_age: StrictInt
    cache_key: StrictStr | None = None
    cache_source: StrictStr | None = None
    cache_age: StrictInt | None = None
    attempts: tuple[RecoveryAttempt, ...]
    call_count: StrictInt
    retry_count: StrictInt
    remaining_budget: StrictInt
    stop_reason: StrictStr
    cache_decision: StrictStr
    eligibility: tuple[EligibilityFact, ...]
    limits: tuple[str, ...]
    outcome: StrictStr
    observation_origin: StrictStr
    score: float | None = None
    mock_invocations: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_timeout_recovery(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the script, bounds, and cache metadata before any mock call."""
    unknown = set(supplied) - set(_REQUIRED_KEYS) - set(_CACHE_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    script = _script(supplied)
    attempts = _bounded_int(
        supplied,
        "max_attempts",
        1,
        _MAX_ATTEMPTS,
        "attempt cap is below the declared bound",
        "attempt cap exceeds the declared bound",
    )
    budget = _bounded_int(
        supplied,
        "call_budget",
        0,
        _MAX_BUDGET,
        "call budget is below the declared bound",
        "call budget exceeds the declared bound",
    )
    request_key = _identifier(supplied, "request_key", "request key")
    expected_source = _identifier(supplied, "expected_source", "expected source")
    permission = _permission(supplied)
    allowed_age = _age(supplied, "allowed_cache_age", "allowed cache age")
    cache_key, cache_source, cache_age = _cache(supplied)
    _resource_bounds(request_key, expected_source, script, attempts, budget)
    values: dict[str, Any] = {
        "response_script": script,
        "max_attempts": attempts,
        "call_budget": budget,
        "request_key": request_key,
        "expected_source": expected_source,
        "allow_cache_reuse": permission,
        "allowed_cache_age": allowed_age,
    }
    if cache_key is not None:
        values["cache_key"] = cache_key
        values["cache_source"] = cache_source
        values["cache_age"] = cache_age
    return _checked(experiment, values)


def estimate_timeout_recovery(
    raw: Mapping[str, Any] | None = None,
) -> TimeoutRecoveryResult:
    """Run one fresh timeout-recovery diagnostic."""
    experiment = _descriptor()
    resolved = resolve_timeout_recovery(experiment, {} if raw is None else raw)
    return _run(resolved)


def execute_read(fixture: str) -> float | None:
    """Return the fixed score for success, and no observation otherwise."""
    if fixture == _SUCCESS:
        return _DIRECT_SCORE
    if fixture in {_TIMEOUT, _INVALID}:
        return None
    raise ContractViolation("OUTPUT_CONTRACT", "response fixture is not an allowed selector")


def read_cache() -> float:
    """Return the fixed synthetic cached score."""
    return _CACHE_SCORE


def _run(resolved: Mapping[str, Any]) -> TimeoutRecoveryResult:
    script = tuple(resolved["response_script"])
    attempts_cap = resolved["max_attempts"]
    budget = resolved["call_budget"]
    cache = _cache_view(resolved)
    if budget == 0:
        return _finish(resolved, (), _STOP_INITIAL, _not_consulted(), _BUDGET_OUTCOME, None, _ORIGIN_NONE)
    trace: list[RecoveryAttempt] = []
    remaining = budget
    for index, fixture in enumerate(script):
        if len(trace) >= attempts_cap:
            return _after_timeout(resolved, tuple(trace), _STOP_ATTEMPTS, cache)
        if remaining <= 0:
            return _after_timeout(resolved, tuple(trace), _STOP_BUDGET, cache)
        remaining -= 1
        observed = execute_read(fixture)
        if fixture == _SUCCESS:
            if observed != _DIRECT_SCORE or not _finite_score(observed):
                raise ContractViolation("OUTPUT_CONTRACT", "the direct observation failed verification")
            trace.append(RecoveryAttempt(fixture=fixture, observation=observed))
            return _finish(
                resolved,
                tuple(trace),
                _STOP_SUCCESS,
                _not_consulted(),
                _DIRECT,
                observed,
                _ORIGIN_DIRECT,
            )
        if fixture == _INVALID:
            trace.append(RecoveryAttempt(fixture=fixture, observation=None))
            return _finish(
                resolved,
                tuple(trace),
                _STOP_INVALID,
                _not_consulted(),
                _INVALID,
                None,
                _ORIGIN_NONE,
            )
        trace.append(RecoveryAttempt(fixture=fixture, observation=None))
        del index
    return _after_timeout(resolved, tuple(trace), _STOP_SCRIPT, cache)


def _after_timeout(
    resolved: Mapping[str, Any],
    trace: tuple[RecoveryAttempt, ...],
    stop: str,
    cache: tuple[str, str, int] | None,
) -> TimeoutRecoveryResult:
    facts = _eligibility(resolved, cache)
    if all(fact.status == _HOLD for fact in facts):
        score = read_cache()
        if score != _CACHE_SCORE or not _finite_score(score):
            raise ContractViolation("OUTPUT_CONTRACT", "the cached observation failed verification")
        return _finish(resolved, trace, stop, (_ELIGIBLE, facts), _FALLBACK, score, _ORIGIN_CACHE)
    failures = tuple(fact.condition for fact in facts if fact.status == _FAIL)
    return _finish(resolved, trace, stop, (_INELIGIBLE, facts), _UNRESOLVED, None, _ORIGIN_NONE, failures)


def _finish(
    resolved: Mapping[str, Any],
    trace: tuple[RecoveryAttempt, ...],
    stop: str,
    cache_state: tuple[str, tuple[EligibilityFact, ...]],
    outcome: str,
    score: float | None,
    origin: str,
    failures: tuple[str, ...] = (),
) -> TimeoutRecoveryResult:
    decision, facts = cache_state
    calls = len(trace)
    remaining = resolved["call_budget"] - calls
    limits = (stop, *failures)
    return TimeoutRecoveryResult(
        response_script=tuple(resolved["response_script"]),
        max_attempts=resolved["max_attempts"],
        call_budget=resolved["call_budget"],
        request_key=resolved["request_key"],
        expected_source=resolved["expected_source"],
        allow_cache_reuse=resolved["allow_cache_reuse"],
        allowed_cache_age=resolved["allowed_cache_age"],
        cache_key=resolved.get("cache_key"),
        cache_source=resolved.get("cache_source"),
        cache_age=resolved.get("cache_age"),
        attempts=trace,
        call_count=calls,
        retry_count=0 if calls == 0 else calls - 1,
        remaining_budget=remaining,
        stop_reason=stop,
        cache_decision=decision,
        eligibility=facts,
        limits=limits,
        outcome=outcome,
        observation_origin=origin,
        score=score,
        mock_invocations=calls,
        outputs=_outputs(trace, calls, remaining, limits, facts, decision, outcome, origin, score),
    )


def _eligibility(
    resolved: Mapping[str, Any],
    cache: tuple[str, str, int] | None,
) -> tuple[EligibilityFact, ...]:
    present = cache is not None
    facts = [EligibilityFact(condition=_REUSE, status=_HOLD if resolved["allow_cache_reuse"] else _FAIL)]
    facts.append(EligibilityFact(condition=_PRESENT, status=_HOLD if present else _FAIL))
    if not present:
        facts.extend(EligibilityFact(condition=name, status=_SKIP) for name in (_KEY, _SOURCE, _AGE))
        return tuple(facts)
    key, source, age = cache
    facts.append(EligibilityFact(condition=_KEY, status=_HOLD if key == resolved["request_key"] else _FAIL))
    facts.append(
        EligibilityFact(condition=_SOURCE, status=_HOLD if source == resolved["expected_source"] else _FAIL)
    )
    age_ok = 0 <= age <= resolved["allowed_cache_age"]
    facts.append(EligibilityFact(condition=_AGE, status=_HOLD if age_ok else _FAIL))
    return tuple(facts)


def _not_consulted() -> tuple[str, tuple[EligibilityFact, ...]]:
    facts = tuple(EligibilityFact(condition=name, status=_SKIP) for name in _CONDITIONS)
    return _NOT_CONSULTED, facts


def _cache_view(resolved: Mapping[str, Any]) -> tuple[str, str, int] | None:
    if "cache_key" not in resolved:
        return None
    return resolved["cache_key"], resolved["cache_source"], resolved["cache_age"]


def _resource_bounds(
    request_key: str,
    expected_source: str,
    script: tuple[str, ...],
    attempts: int,
    budget: int,
) -> None:
    if len(request_key) + attempts + budget > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "recovery work exceeds the declared bound")
    if len(expected_source) + len(script) + attempts > _MAX_TRACE:
        raise ContractViolation("INVALID_PARAMETER", "trace size exceeds the declared bound")
    if sum(len(item) for item in script) + len(request_key) > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized recovery output exceeds the declared bound",
        )


def _script(supplied: Mapping[str, Any]) -> tuple[str, ...]:
    if "response_script" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "response_script is required")
    value = supplied["response_script"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "response_script rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "response_script requires a list")
    if len(value) < 1:
        raise ContractViolation("INVALID_PARAMETER", "response script must be nonempty")
    if len(value) > _MAX_SCRIPT:
        raise ContractViolation("INVALID_PARAMETER", "script size exceeds the declared bound")
    items: list[str] = []
    for item in value:
        if type(item) is not str or item not in _FIXTURES:
            raise ContractViolation("INVALID_PARAMETER", "response fixture is not an allowed selector")
        items.append(item)
    return tuple(items)


def _bounded_int(
    supplied: Mapping[str, Any],
    key: str,
    low: int,
    high: int,
    below: str,
    above: str,
) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < low:
        raise ContractViolation("INVALID_PARAMETER", below)
    if value > high:
        raise ContractViolation("INVALID_PARAMETER", above)
    return value


def _identifier(supplied: Mapping[str, Any], key: str, label: str) -> str:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a string")
    if value == "":
        raise ContractViolation("INVALID_PARAMETER", f"{label} must be nonempty")
    if len(value) > _MAX_KEY:
        raise ContractViolation("INVALID_PARAMETER", f"{label} exceeds the declared bound")
    return value


def _age(supplied: Mapping[str, Any], key: str, label: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", f"{label} must be nonnegative")
    if value > _MAX_AGE:
        raise ContractViolation("INVALID_PARAMETER", f"{label} exceeds the declared bound")
    return value


def _permission(supplied: Mapping[str, Any]) -> bool:
    if "allow_cache_reuse" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "allow_cache_reuse is required")
    value = supplied["allow_cache_reuse"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "allow_cache_reuse rejects explicit null")
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", "allow_cache_reuse requires a bool")
    return value


def _cache(supplied: Mapping[str, Any]) -> tuple[str | None, str | None, int | None]:
    present = [key for key in _CACHE_KEYS if key in supplied]
    if not present:
        return None, None, None
    if len(present) != len(_CACHE_KEYS):
        raise ContractViolation("INVALID_PARAMETER", "cache metadata is incomplete")
    return (
        _identifier(supplied, "cache_key", "cache key"),
        _identifier(supplied, "cache_source", "cache source"),
        _age(supplied, "cache_age", "cache age"),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == RECOVERY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged timeout recovery descriptor is missing")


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


def _finite_score(score: float | None) -> bool:
    return type(score) is float and math.isfinite(score)


def _outputs(
    trace: tuple[RecoveryAttempt, ...],
    calls: int,
    remaining: int,
    limits: tuple[str, ...],
    facts: tuple[EligibilityFact, ...],
    decision: str,
    outcome: str,
    origin: str,
    score: float | None,
) -> tuple[OutputValue, ...]:
    retries = 0 if calls == 0 else calls - 1
    outputs: list[OutputValue] = [
        _attempt_table(trace),
        _code_table("limits", "limit", limits, _STOP_CODES | _FAILURE_CODES),
        _eligibility_table(facts),
        _count("call_count", calls),
        _count("retry_count", retries),
        _count("remaining_budget", remaining),
        _count("outcome", _OUTCOME_CODES[outcome]),
        _count("observation_origin", _ORIGIN_CODES[origin]),
        _count("cache_decision", _DECISION_CODES[decision]),
    ]
    if score is not None:
        outputs.append(
            OutputValue(
                output_id="score",
                scalar=ScalarValue(state="finite", value=score, unit="1"),
            )
        )
    return tuple(outputs)


def _attempt_table(trace: tuple[RecoveryAttempt, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="count"),
            ScalarValue(state="finite", value=_FIXTURE_CODES[attempt.fixture], unit="count"),
            _observation_cell(attempt.observation),
        )
        for index, attempt in enumerate(trace, start=1)
    )
    return _table("trace", ("attempt", "fixture", "observation"), ("int", "int", "tagged_scalar"), rows)


def _eligibility_table(facts: tuple[EligibilityFact, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=_CONDITION_CODES[fact.condition], unit="count"),
            ScalarValue(state="finite", value=_FACT_CODES[fact.status], unit="count"),
        )
        for fact in facts
    )
    return _table("eligibility", ("condition", "status"), ("int", "int"), rows)


def _code_table(
    output_id: str,
    column_id: str,
    names: tuple[str, ...],
    codes: Mapping[str, int],
) -> OutputValue:
    rows = tuple((ScalarValue(state="finite", value=codes[name], unit="count"),) for name in names)
    return _table(output_id, (column_id,), ("int",), rows)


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


def _observation_cell(observation: float | None) -> ScalarValue:
    if observation is None:
        return ScalarValue(state="unavailable", reason_code="not_observed", unit="1")
    return ScalarValue(state="finite", value=observation, unit="1")


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
