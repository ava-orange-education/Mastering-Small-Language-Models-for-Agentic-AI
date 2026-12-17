"""Independent fixtures for a synthetic retraining-review trigger."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import retraining_review_trigger as review
from utm_lab.estimates.retraining_review_trigger import estimate_retraining_review

_KEYS = (
    "data_drift",
    "performance_degradation",
    "policy_urgency",
    "business_impact",
)
_SIGNALS = (2000, 5000, 9000, 4000)
_WEIGHTS = (2500, 2500, 2500, 2500)


def test_equal_weights_use_the_exact_numerator_and_policy_precedence() -> None:
    below = estimate_retraining_review(_values(_SIGNALS, _WEIGHTS, 6000, False))
    assert below.numerator == 50_000_000
    assert below.urgency == 0.5
    assert below.threshold_met == 0
    assert below.decision == "below_threshold"
    assert below.decision_code == 3
    required = estimate_retraining_review(_values(_SIGNALS, _WEIGHTS, 6000, True))
    assert required.numerator == 50_000_000
    assert required.threshold_met == 0
    assert required.decision == "policy_required"
    assert required.decision_code == 1
    met = estimate_retraining_review(_values(_SIGNALS, _WEIGHTS, 5000, False))
    assert met.numerator == 50_000_000
    assert met.threshold_met == 1
    assert met.decision == "threshold_met"
    assert met.decision_code == 2
    overridden = estimate_retraining_review(_values(_SIGNALS, _WEIGHTS, 5000, True))
    assert overridden.threshold_met == 1
    assert overridden.decision == "policy_required"


def test_near_threshold_stays_below_on_the_exact_numerator() -> None:
    scored = estimate_retraining_review(
        _values((6000, 5999, 0, 0), (9999, 1, 0, 0), 6000, False)
    )
    assert scored.numerator == 59_999_999
    assert scored.urgency == 59_999_999 / 100_000_000
    assert scored.threshold_met == 0
    assert scored.decision == "below_threshold"


def test_bounds_and_zero_weights_are_admitted() -> None:
    zeros = estimate_retraining_review(_values((0, 0, 0, 0), _WEIGHTS, 0, False))
    assert zeros.numerator == 0
    assert zeros.urgency == 0.0
    assert zeros.threshold_met == 1
    assert zeros.decision == "threshold_met"
    maximum = estimate_retraining_review(
        _values((10_000, 10_000, 10_000, 10_000), _WEIGHTS, 10_000, False)
    )
    assert maximum.numerator == 100_000_000
    assert maximum.urgency == 1.0
    assert maximum.threshold_met == 1
    concentrated = estimate_retraining_review(
        _values(_SIGNALS, (10_000, 0, 0, 0), 2000, False)
    )
    assert concentrated.numerator == 20_000_000
    assert concentrated.urgency == 0.2
    assert concentrated.threshold_met == 1


def test_malformed_inputs_fail_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("review scoring ran")

    monkeypatch.setattr(review, "evaluate_retraining_review", _blocked)
    signals = _named(_SIGNALS)
    weights = _named(_WEIGHTS)
    rejected = (
        _values(_SIGNALS, (2500, 2500, 2500, 2501), 6000, False),
        _values(_SIGNALS, (0, 0, 0, 0), 6000, False),
        _values((-1, 5000, 9000, 4000), _WEIGHTS, 6000, False),
        _values((10_001, 5000, 9000, 4000), _WEIGHTS, 6000, False),
        _values(_SIGNALS, _WEIGHTS, -1, False),
        _values(_SIGNALS, _WEIGHTS, 10_001, False),
        _values(_SIGNALS, _WEIGHTS, 6000.0, False),
        _values((True, 5000, 9000, 4000), _WEIGHTS, 6000, False),
        _values((2000.0, 5000, 9000, 4000), _WEIGHTS, 6000, False),
        {**_values(_SIGNALS, _WEIGHTS, 6000, False), "note": 1},
        {
            "signals_bps": {key: value for key, value in signals.items() if key != "data_drift"},
            "weights_bps": weights,
            "threshold_bps": 6000,
            "mandatory_policy_review": False,
        },
        {
            "signals_bps": {**signals, "extra": 1},
            "weights_bps": weights,
            "threshold_bps": 6000,
            "mandatory_policy_review": False,
        },
        {**_values(_SIGNALS, _WEIGHTS, 6000, False), "mandatory_policy_review": 1},
        {**_values(_SIGNALS, _WEIGHTS, 6000, False), "mandatory_policy_review": None},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_retraining_review(values)
    assert calls == []


def _named(values: tuple[int, ...]) -> dict[str, int]:
    return dict(zip(_KEYS, values, strict=True))


def _values(
    signals: tuple[object, ...],
    weights: tuple[object, ...],
    threshold: object,
    policy: object,
) -> dict[str, object]:
    return {
        "signals_bps": dict(zip(_KEYS, signals, strict=True)),
        "weights_bps": dict(zip(_KEYS, weights, strict=True)),
        "threshold_bps": threshold,
        "mandatory_policy_review": policy,
    }
