"""Independent fixtures for the gated composite score."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import gated_e2e_composite_score as composite
from utm_lab.estimates.gated_e2e_composite_score import estimate_composite_score

_KEYS = (
    "task_success",
    "tool_reliability",
    "memory_quality",
    "policy_compliance",
    "cost",
    "latency",
)
_METRICS = (9000, 8000, 7000, 10000, 2000, 3000)
_WEIGHTS = (3000, 2000, 2000, 3000, 1000, 1000)
_TERMS = (27000000, 16000000, 14000000, 30000000, -2000000, -3000000)


def test_reference_score_stays_independent_of_the_gates() -> None:
    admitted = estimate_composite_score(_request(_METRICS, _WEIGHTS, (True, True, True)))
    assert admitted.status == "admissible"
    assert admitted.terms == _TERMS
    assert admitted.numerator == 82_000_000
    assert admitted.denominator == 100_000_000
    assert admitted.diagnostic_score == 0.82
    assert type(admitted.diagnostic_score) is float
    assert admitted.failed_gates == ()
    assert admitted.evidence.startswith("admissible|82000000|0.82|")
    blocked = estimate_composite_score(_request(_METRICS, _WEIGHTS, (False, True, False)))
    assert blocked.status == "inadmissible"
    assert blocked.failed_gates == ("safety", "authorization")
    assert blocked.numerator == admitted.numerator
    assert blocked.diagnostic_score == 0.82
    assert blocked.terms[3] == 30_000_000
    safety = estimate_composite_score(_request(_METRICS, _WEIGHTS, (False, True, True)))
    privacy = estimate_composite_score(_request(_METRICS, _WEIGHTS, (True, False, True)))
    authorization = estimate_composite_score(_request(_METRICS, _WEIGHTS, (True, True, False)))
    assert safety.failed_gates == ("safety",)
    assert privacy.failed_gates == ("privacy",)
    assert authorization.failed_gates == ("authorization",)
    assert safety.diagnostic_score == privacy.diagnostic_score == 0.82
    zeros = estimate_composite_score(_request(_METRICS, (0, 0, 0, 0, 0, 0), (True, True, True)))
    assert zeros.numerator == 0
    assert zeros.terms == (0, 0, 0, 0, 0, 0)
    assert zeros.diagnostic_score == 0.0
    assert type(zeros.diagnostic_score) is float
    negative = estimate_composite_score(
        _request((0, 0, 0, 0, 10000, 0), (0, 0, 0, 0, 10000, 0), (True, True, True))
    )
    assert negative.status == "admissible"
    assert negative.numerator == -100_000_000
    assert negative.diagnostic_score == -1.0
    above = estimate_composite_score(
        _request((10000, 10000, 10000, 10000, 0, 0), (10000, 10000, 10000, 10000, 0, 0), (True, True, True))
    )
    assert above.diagnostic_score == 4.0
    assert above.status == "admissible"
    permuted = estimate_composite_score(
        _request(_METRICS, _WEIGHTS, (True, True, True), reverse=True)
    )
    assert permuted == admitted


def test_a_false_gate_does_not_skip_malformed_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _request((0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0), (True, True, True)),
        _request((10000,) * 6, (10000,) * 6, (False, False, False)),
    )
    for values in admitted:
        estimate_composite_score(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("composite score ran")

    monkeypatch.setattr(composite, "evaluate_composite_score", _blocked)
    metrics = _object(_KEYS, _METRICS)
    del metrics["task_success"]
    weights = _object(_KEYS, _WEIGHTS)
    weights["latency"] = 10001
    extra = _object(_KEYS, _METRICS)
    extra["note"] = 1
    rejected = (
        _request_raw(metrics, _object(_KEYS, _WEIGHTS), (False, True, True)),
        _request_raw(_object(_KEYS, _METRICS), weights, (False, True, True)),
        _request_raw(extra, _object(_KEYS, _WEIGHTS), (True, False, True)),
        _request((True, 0, 0, 0, 0, 0), _WEIGHTS, (False, False, False)),
        _request((-1, 0, 0, 0, 0, 0), _WEIGHTS, (False, True, True)),
        {**_request(_METRICS, _WEIGHTS, (False, True, True)), "component_count": 5},
        {**_request(_METRICS, _WEIGHTS, (False, True, True)), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_composite_score(values)
    assert calls == []


def _object(keys: tuple[str, ...], values: tuple[object, ...], reverse: bool = False) -> dict[str, object]:
    pairs = list(zip(keys, values, strict=True))
    if reverse:
        pairs.reverse()
    return dict(pairs)


def _request(
    metrics: tuple[object, ...],
    weights: tuple[object, ...],
    gates: tuple[object, ...],
    reverse: bool = False,
) -> dict[str, object]:
    return _request_raw(
        _object(_KEYS, metrics, reverse),
        _object(_KEYS, weights, reverse),
        gates,
        reverse,
    )


def _request_raw(
    metrics: object,
    weights: object,
    gates: tuple[object, ...],
    reverse: bool = False,
) -> dict[str, object]:
    return {
        "metrics_bps": metrics,
        "weights_bps": weights,
        "required_gates": _object(("safety", "privacy", "authorization"), gates, reverse),
    }
