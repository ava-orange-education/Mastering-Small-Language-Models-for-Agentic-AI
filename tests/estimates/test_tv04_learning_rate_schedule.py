"""Independent checks for the linear warmup and cosine learning-rate schedule."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.learning_rate_schedule import _descriptor as descriptor
from utm_lab.estimates.learning_rate_schedule import (
    estimate_learning_rate_schedule,
    resolve_learning_rate_schedule,
)

_TOLERANCE = 1e-12
_SQRT2 = math.sqrt(2)


def _rates(**overrides: object) -> tuple[float, ...]:
    payload: dict[str, object] = {
        "total_steps": 6,
        "warmup_steps": 2,
        "eta_min": 0.2,
        "eta_max": 0.8,
        "steps": [0, 1, 2, 3, 4, 5, 6],
    }
    payload.update(overrides)
    return estimate_learning_rate_schedule(payload).rates


def _close(actual: tuple[float, ...], expected: list[float]) -> None:
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected, strict=True):
        assert math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def test_tv04_primary_fixture_and_exact_endpoints() -> None:
    result = estimate_learning_rate_schedule(
        {
            "total_steps": 6,
            "warmup_steps": 2,
            "eta_min": 0.2,
            "eta_max": 0.8,
            "steps": [0, 1, 2, 3, 4, 5, 6],
        }
    )
    expected = [
        0.0,
        0.4,
        0.8,
        0.5 + 0.15 * _SQRT2,
        0.5,
        0.5 - 0.15 * _SQRT2,
        0.2,
    ]
    _close(result.rates, expected)
    assert result.rates[0] == 0.0
    assert result.rates[2] == 0.8
    assert result.rates[6] == 0.2
    assert result.policy == "warmup_cosine"
    assert result.steps == (0, 1, 2, 3, 4, 5, 6)
    table = result.outputs[0].table
    assert table is not None
    assert [row[0].value for row in table.rows] == [0, 1, 2, 3, 4, 5, 6]
    assert [row[1].value for row in table.rows] == list(result.rates)


def test_tv04_derived_endpoint_policies() -> None:
    payload = {
        "total_steps": 6,
        "eta_min": 0.2,
        "eta_max": 0.8,
        "steps": [0, 3, 6],
    }
    no_warmup = estimate_learning_rate_schedule({**payload, "warmup_steps": 0})
    warmup_only = estimate_learning_rate_schedule({**payload, "warmup_steps": 6})
    assert no_warmup.rates == (0.8, 0.5, 0.2)
    assert no_warmup.policy == "no_warmup"
    assert warmup_only.rates == (0.0, 0.4, 0.8)
    assert warmup_only.policy == "warmup_only"
    assert no_warmup.rates[0] == 0.8 and no_warmup.rates[2] == 0.2
    assert warmup_only.rates[0] == 0.0 and warmup_only.rates[2] == 0.8


def test_tv04_equal_rates_zero_rates_and_monotonicity() -> None:
    equal = _rates(eta_min=0.5, eta_max=0.5)
    assert equal[0] == 0.0
    assert equal[1] == 0.25
    assert equal[2:] == (0.5, 0.5, 0.5, 0.5, 0.5)
    zeros = _rates(eta_min=0.0, eta_max=0.0)
    assert zeros == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    chronological = _rates()
    assert chronological[0] <= chronological[1] <= chronological[2]
    assert chronological[2] >= chronological[3] >= chronological[4] >= chronological[5] >= chronological[6]


def test_tv04_preserves_repeated_and_out_of_order_queries() -> None:
    result = estimate_learning_rate_schedule(
        {
            "total_steps": 6,
            "warmup_steps": 2,
            "eta_min": 0.2,
            "eta_max": 0.8,
            "steps": [6, 2, 0, 2],
        }
    )
    assert result.steps == (6, 2, 0, 2)
    assert result.rates == (0.2, 0.8, 0.0, 0.8)


def test_tv04_rejects_malformed_values_before_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("schedule evaluation must not run")

    monkeypatch.setattr("utm_lab.estimates.learning_rate_schedule._evaluate", fail)
    experiment = descriptor()
    cases = [
        ({"total_steps": True, "warmup_steps": 2, "eta_min": 0.2, "eta_max": 0.8, "steps": [0]}, "total_steps requires an int"),
        ({"total_steps": 0, "warmup_steps": 0, "eta_min": 0.2, "eta_max": 0.8, "steps": [0]}, "total_steps must be positive"),
        ({"total_steps": 6, "warmup_steps": 1.0, "eta_min": 0.2, "eta_max": 0.8, "steps": [0]}, "warmup_steps requires an int"),
        ({"total_steps": 6, "warmup_steps": -1, "eta_min": 0.2, "eta_max": 0.8, "steps": [0]}, "warmup_steps must be nonnegative"),
        ({"total_steps": 2, "warmup_steps": 3, "eta_min": 0.2, "eta_max": 0.8, "steps": [0]}, "warmup_steps exceeds total_steps"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": 1, "eta_max": 0.8, "steps": [0]}, "eta_min requires a float"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": 0.2, "eta_max": True, "steps": [0]}, "eta_max requires a float"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": float("nan"), "eta_max": 0.8, "steps": [0]}, "eta_min rejects nonfinite"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": 0.2, "eta_max": float("inf"), "steps": [0]}, "eta_max rejects nonfinite"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": -0.1, "eta_max": 0.8, "steps": [0]}, "eta_min must be nonnegative"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": 0.8, "eta_max": 0.2, "steps": [0]}, "eta_min exceeds eta_max"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": 0.2, "eta_max": 0.8, "steps": None}, "steps rejects explicit null"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": 0.2, "eta_max": 0.8, "steps": "0"}, "steps requires a list"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": 0.2, "eta_max": 0.8, "steps": []}, "steps must be nonempty"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": 0.2, "eta_max": 0.8, "steps": [1.0]}, "steps must be integers"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": 0.2, "eta_max": 0.8, "steps": [7]}, "steps are outside"),
        ({"total_steps": 6, "warmup_steps": 2, "eta_min": 0.2, "eta_max": 0.8, "steps": [-1]}, "steps are outside"),
    ]
    for payload, message in cases:
        with pytest.raises(ContractViolation, match=message):
            resolve_learning_rate_schedule(experiment, payload)


def test_tv04_accepts_and_rejects_declared_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"count": 0}

    def count(experiment: object, resolved: object) -> object:
        calls["count"] += 1
        from utm_lab.estimates.learning_rate_schedule import _evaluate as original

        return original(experiment, resolved)  # type: ignore[arg-type]

    monkeypatch.setattr("utm_lab.estimates.learning_rate_schedule._evaluate", count)
    experiment = descriptor()
    admitted = [
        {"total_steps": 64, "warmup_steps": 0, "eta_min": 0.0, "eta_max": 0.8, "steps": [0]},
        {"total_steps": 32, "warmup_steps": 32, "eta_min": 0.2, "eta_max": 0.8, "steps": [0]},
        {"total_steps": 1, "warmup_steps": 0, "eta_min": 0.0, "eta_max": 4.0, "steps": [0]},
        {"total_steps": 1, "warmup_steps": 0, "eta_min": 0.5, "eta_max": 0.5, "steps": [0] * 12},
        {"total_steps": 7, "warmup_steps": 0, "eta_min": 0.0, "eta_max": 0.5, "steps": [0] * 8},
        {"total_steps": 1, "warmup_steps": 0, "eta_min": 0.0, "eta_max": 4.0, "steps": [0] * 9},
    ]
    for payload in admitted:
        resolve_learning_rate_schedule(experiment, payload)
    assert calls["count"] == 0
    rejected = [
        ({"total_steps": 65, "warmup_steps": 0, "eta_min": 0.0, "eta_max": 0.8, "steps": [0]}, "total steps exceed"),
        ({"total_steps": 64, "warmup_steps": 33, "eta_min": 0.2, "eta_max": 0.8, "steps": [0]}, "warmup steps exceed"),
        ({"total_steps": 1, "warmup_steps": 0, "eta_min": 0.0, "eta_max": 4.5, "steps": [0]}, "rate magnitude exceeds"),
        ({"total_steps": 1, "warmup_steps": 0, "eta_min": 0.5, "eta_max": 0.5, "steps": [0] * 13}, "query count exceeds"),
        ({"total_steps": 8, "warmup_steps": 0, "eta_min": 0.0, "eta_max": 0.5, "steps": [0] * 8}, "schedule work exceeds"),
        ({"total_steps": 1, "warmup_steps": 0, "eta_min": 0.0, "eta_max": 4.0, "steps": [0] * 10}, "serialized schedule exceeds"),
    ]
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve_learning_rate_schedule(experiment, payload)
    assert calls["count"] == 0
