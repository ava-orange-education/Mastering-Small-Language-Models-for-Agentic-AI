"""Source-mixture probabilities and largest-remainder budget planning."""

import math
from fractions import Fraction

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.source_mixture import estimate_source_mixture

_MASSES = [0, 1, 9]
_TOLERANCE = 1e-12


def _request(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "masses": _MASSES,
        "alpha": 0.0,
        "budget": 9,
    }
    values.update(overrides)
    return values


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def test_tv04_three_alpha_fixtures_match_exact_counts() -> None:
    uniform = estimate_source_mixture(_request())
    assert uniform.counts == (0, 5, 4)
    assert sum(uniform.counts) == 9
    for actual, expected in zip(uniform.probabilities, (0.0, 0.5, 0.5), strict=True):
        _close(actual, expected)
    for actual, expected in zip(uniform.quotas, (0.0, 4.5, 4.5), strict=True):
        _close(actual, expected)

    square = estimate_source_mixture(_request(alpha=0.5, budget=10))
    assert square.counts == (0, 3, 7)
    assert sum(square.counts) == 10
    for actual, expected in zip(square.probabilities, (0.0, 0.25, 0.75), strict=True):
        _close(actual, expected)
    for actual, expected in zip(square.quotas, (0.0, 2.5, 7.5), strict=True):
        _close(actual, expected)

    linear = estimate_source_mixture(_request(alpha=1.0, budget=10))
    assert linear.counts == (0, 1, 9)
    assert sum(linear.counts) == 10
    for actual, expected in zip(linear.probabilities, (0.0, 0.1, 0.9), strict=True):
        _close(actual, expected)
    for actual, expected in zip(linear.quotas, (0.0, 1.0, 9.0), strict=True):
        _close(actual, expected)


def test_tv04_zero_budget_single_source_and_conservation() -> None:
    paused = estimate_source_mixture(_request(budget=0))
    assert paused.counts == (0, 0, 0)
    assert paused.quotas == (0.0, 0.0, 0.0)
    for actual, expected in zip(paused.probabilities, (0.0, 0.5, 0.5), strict=True):
        _close(actual, expected)
    assert sum(paused.probabilities) == pytest.approx(1.0, rel=_TOLERANCE, abs=_TOLERANCE)

    sole = estimate_source_mixture(_request(masses=[0, 7, 0], alpha=1.0, budget=10))
    assert sole.counts == (0, 10, 0)
    assert sole.probabilities[1] == 1.0
    assert sole.probabilities[0] == 0.0 and sole.probabilities[2] == 0.0
    assert sole.positive_count == 1
    assert sum(sole.counts) == sole.budget

    repeated = estimate_source_mixture(_request(alpha=1.0, budget=10))
    assert repeated == estimate_source_mixture(_request(alpha=1.0, budget=10))
    assert repeated.masses == (0, 1, 9)


def test_tv04_exact_tie_and_close_remainder_follow_weight_ratios() -> None:
    tie = estimate_source_mixture(_request(masses=[1, 1, 1], alpha=1.0, budget=1))
    assert tie.counts == (1, 0, 0)
    assert sum(tie.counts) == 1

    masses = [1, 1, 4]
    budget = 10
    total = sum(masses)
    quotas = [Fraction(budget * mass, total) for mass in masses]
    assert quotas == [Fraction(5, 3), Fraction(5, 3), Fraction(20, 3)]
    remainders = [quota - math.floor(quota) for quota in quotas]
    assert remainders == [Fraction(2, 3), Fraction(2, 3), Fraction(2, 3)]
    exact = estimate_source_mixture(_request(masses=masses, alpha=1.0, budget=budget))
    assert exact.counts == (2, 2, 6)
    assert sum(exact.counts) == budget
    float_quotas = [budget * mass / total for mass in masses]
    float_floors = [math.floor(quota) for quota in float_quotas]
    float_remainders = [quota - floor for quota, floor in zip(float_quotas, float_floors, strict=True)]
    order = sorted(range(len(masses)), key=lambda index: (-float_remainders[index], index))
    floated = float_floors[:]
    for index in order[: budget - sum(float_floors)]:
        floated[index] += 1
    assert floated == [2, 1, 7]
    assert exact.counts != tuple(floated)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"masses": None}, "masses rejects explicit null"),
        ({"masses": "1,9"}, "masses requires a list"),
        ({"masses": []}, "masses requires a positive source"),
        ({"masses": [0, 0, 0]}, "masses requires a positive source"),
        ({"masses": [True]}, "masses must be integers"),
        ({"masses": [1.0]}, "masses must be integers"),
        ({"masses": ["1"]}, "masses must be integers"),
        ({"masses": [-1]}, "masses must be nonnegative"),
        ({"alpha": True}, "alpha requires a float"),
        ({"alpha": 1}, "alpha requires a float"),
        ({"alpha": "0.5"}, "alpha requires a float"),
        ({"alpha": float("nan")}, "alpha rejects nonfinite values"),
        ({"alpha": float("inf")}, "alpha rejects nonfinite values"),
        ({"alpha": -0.1}, "alpha is outside"),
        ({"alpha": 1.1}, "alpha is outside"),
        ({"budget": True}, "budget requires an int"),
        ({"budget": "9"}, "budget requires an int"),
        ({"budget": -1}, "budget must be nonnegative"),
        ({"masses": [1] * 9}, "source count exceeds"),
        ({"masses": [33]}, "mass exceeds"),
        ({"masses": [16, 16, 1]}, "aggregate mass exceeds"),
        ({"budget": 129}, "planning budget exceeds"),
        ({"masses": [9, 1, 1, 1]}, "mixture work exceeds"),
        ({"masses": [1, 1, 1, 1], "alpha": 0.5, "budget": 10}, "rational operand size exceeds"),
        ({"masses": [1, 0, 0, 0, 0, 0, 0, 0], "alpha": 1.0, "budget": 96}, "serialized mixture plan exceeds"),
    ],
)
def test_tv04_malformed_and_over_limit_inputs_do_not_power(
    overrides: dict[str, object],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("powering ran")

    monkeypatch.setattr("utm_lab.estimates.source_mixture._plan", fail)
    monkeypatch.setattr("utm_lab.estimates.source_mixture._binary_weight", fail)
    payload = _request()
    payload.update(overrides)
    with pytest.raises(ContractViolation, match=message):
        estimate_source_mixture(payload)


def test_tv04_endpoint_alpha_does_not_use_binary_power(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("powering ran")

    monkeypatch.setattr("utm_lab.estimates.source_mixture._binary_weight", fail)
    assert estimate_source_mixture(_request()).counts == (0, 5, 4)
    assert estimate_source_mixture(_request(alpha=1.0, budget=10)).counts == (0, 1, 9)


def test_tv04_accepted_limit_boundaries() -> None:
    admitted = (
        _request(masses=[1, 0, 0, 0, 0, 0, 0, 0], budget=1),
        _request(masses=[32], budget=1),
        _request(masses=[16, 16], budget=1),
        _request(masses=[1], budget=128),
        _request(masses=[8, 1, 1, 1], alpha=1.0, budget=1),
        _request(masses=[1, 1], alpha=0.5, budget=32),
        _request(masses=[1, 0, 0, 0, 0, 0, 0, 0], alpha=1.0, budget=64),
        _request(source_count=3),
    )
    results = [estimate_source_mixture(item) for item in admitted]
    assert len(results[0].masses) == 8 and results[0].counts[0] == 1
    assert results[1].counts == (1,)
    assert sum(results[2].counts) == 1
    assert sum(results[3].counts) == 128
    assert results[4].counts[0] >= 0
    assert sum(results[6].counts) == 64
    assert results[7].masses == (0, 1, 9)
    with pytest.raises(ContractViolation, match="source_count does not match"):
        estimate_source_mixture(_request(source_count=2))
    with pytest.raises(ContractViolation, match="source_count requires an int"):
        estimate_source_mixture(_request(source_count=True))
    with pytest.raises(ContractViolation, match="masses is required"):
        estimate_source_mixture({"alpha": 0.0, "budget": 1})
