"""Temperature softmax, stable log probabilities, and greedy ties."""

import math

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import SOFTMAX_EXPERIMENT_ID
from utm_lab.estimates.temperature_softmax_and_greedy import (
    COMPARISON_TOLERANCE,
    estimate_temperature_softmax,
    resolve_temperature_softmax,
)

_PUBLISHED = {
    500: (0.8668133321973349, 0.11731042782619835, 0.015876239976466772),
    1000: (0.6652409557748218, 0.24472847105479764, 0.09003057317038043),
    2000: (0.506480391055654, 0.3071958857184984, 0.18632372322584756),
}


def _request(identifiers, logits, temperature_milli):
    return {
        "vocabulary_ids": identifiers,
        "logits": logits,
        "temperature_milli": temperature_milli,
    }


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=COMPARISON_TOLERANCE, abs_tol=COMPARISON_TOLERANCE)


def test_three_temperatures_keep_the_same_greedy_id() -> None:
    identifiers = [11, 3, 7]
    logits = [2, 1, 0]
    for milli, expected in _PUBLISHED.items():
        result = estimate_temperature_softmax(_request(identifiers, logits, milli))
        assert identifiers == [11, 3, 7] and logits == [2, 1, 0]
        assert result.temperature == milli / 1000
        assert all(_close(actual, target) for actual, target in zip(result.probabilities, expected, strict=True))
        assert math.isclose(sum(result.probabilities), 1.0, rel_tol=1e-12, abs_tol=1e-12)
        assert result.greedy_id == 11 and result.argmax_ids == (11,)
        assert result.underflow_ids == ()


def test_shift_uniform_tie_permutation_and_underflow() -> None:
    base = estimate_temperature_softmax(_request([11, 3, 7], [2, 1, 0], 1000))
    shifted = estimate_temperature_softmax(_request([11, 3, 7], [102, 101, 100], 1000))
    assert shifted.probabilities == base.probabilities
    assert shifted.log_probabilities == base.log_probabilities
    uniform = estimate_temperature_softmax(_request([7, 3, 11], [4, 4, 4], 1000))
    assert all(_close(item, 1 / 3) for item in uniform.probabilities)
    assert uniform.argmax_ids == (7, 3, 11) and uniform.greedy_id == 7
    tied = estimate_temperature_softmax(_request([11, 3, 7], [4, 0, 4], 1000))
    assert tied.argmax_ids == (11, 7) and tied.greedy_id == 11
    original = [11, 3, 7]
    original_logits = [2, 1, 0]
    permuted = estimate_temperature_softmax(_request([7, 11, 3], [0, 2, 1], 1000))
    assert original == [11, 3, 7] and original_logits == [2, 1, 0]
    assert permuted.vocabulary_ids == (7, 11, 3) and permuted.logits == (0, 2, 1)
    assert permuted.greedy_id == 11
    assert _close(permuted.probabilities[1], base.probabilities[0])
    underflow = estimate_temperature_softmax(_request([7, 3], [1000, -1000], 1))
    assert underflow.probabilities == (1.0, 0.0)
    assert underflow.log_probabilities == (0.0, -2000000.0)
    assert underflow.underflow_ids == (3,) and underflow.greedy_id == 7
    assert underflow.evidence == (
        "7:1000;3:-1000|0.001|1.0;0.0|0.0;-2000000.0|7|7|3"
    )


def test_singleton_eight_classes_and_temperature_bound() -> None:
    single = estimate_temperature_softmax(_request([65535], [0], 10000))
    assert single.temperature == 10.0
    assert single.probabilities == (1.0,) and single.log_probabilities == (0.0,)
    assert single.greedy_id == 65535 and single.underflow_ids == ()
    identifiers = [*list(range(7)), 65535]
    wide = estimate_temperature_softmax(_request(identifiers, [0] * 8, 1000))
    assert wide.vocabulary_ids[0] == 0 and wide.vocabulary_ids[-1] == 65535
    assert len(wide.probabilities) == 8
    assert all(_close(item, 0.125) for item in wide.probabilities)
    assert wide.argmax_ids == tuple(identifiers) and wide.greedy_id == 0
    assert wide.underflow_ids == ()
    bounded = estimate_temperature_softmax(_request([0, 65535], [1000, -1000], 10000))
    assert bounded.temperature == 10.0 and bounded.underflow_ids == ()
    assert bounded.probabilities[0] > 0.0 and bounded.probabilities[1] > 0.0
    assert bounded.greedy_id == 0


def test_reentry_accepts_the_derived_count() -> None:
    experiment = next(
        item for item in load_catalog().discover() if item.experiment_id == SOFTMAX_EXPERIMENT_ID
    )
    resolved = resolve_temperature_softmax(experiment, _request([11, 3, 7], [2, 1, 0], 1000))
    assert resolve_temperature_softmax(experiment, resolved) == resolved


def test_preflight_rejects_invalid_logits_before_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.temperature_softmax_and_greedy.evaluate_temperature_softmax",
        rejected,
    )
    base = _request([11, 3, 7], [2, 1, 0], 1000)
    payloads = [
        {},
        {**base, "note": "extra"},
        _request([True, 3, 7], [2, 1, 0], 1000),
        _request([11, 3, 7], [2.0, 1, 0], 1000),
        _request([11, 3, 7], [2, 1, 0], 1000.0),
        _request([11, 11, 7], [2, 1, 0], 1000),
        _request([11, 3], [2, 1, 0], 1000),
        _request([], [], 1000),
        _request(list(range(9)), [0] * 9, 1000),
        _request([-1], [0], 1000),
        _request([65536], [0], 65536),
        _request([11], [-1001], 1000),
        _request([11], [1001], 1000),
        _request([11, 3, 7], [2, 1, 0], 0),
        _request([11, 3, 7], [2, 1, 0], 10001),
        {"logits": [0], "temperature_milli": 1000},
        {**base, "vocabulary_ids": None},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_temperature_softmax(payload)
    assert calls == []
