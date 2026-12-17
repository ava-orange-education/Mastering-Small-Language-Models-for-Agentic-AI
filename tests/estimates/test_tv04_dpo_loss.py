"""Independent checks for the single-pair DPO loss."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.dpo_loss import _descriptor as descriptor
from utm_lab.estimates.dpo_loss import estimate_dpo_loss, resolve_dpo_loss

_TOLERANCE = 1e-12


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _pair(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "preferred_policy": [-0.5, -1.5],
        "preferred_reference": [-1.0, -2.0],
        "dispreferred_policy": [-2.0],
        "dispreferred_reference": [-1.5],
        "beta": 2.0,
    }
    payload.update(overrides)
    return payload


def test_tv04_primary_fixture_sums_margins_and_loss() -> None:
    result = estimate_dpo_loss(_pair())
    assert result.preferred_policy_sum == -2.0
    assert result.preferred_reference_sum == -3.0
    assert result.dispreferred_policy_sum == -2.0
    assert result.dispreferred_reference_sum == -1.5
    assert result.preferred_relative == 1.0
    assert result.dispreferred_relative == -0.5
    assert result.delta == 1.5
    assert result.z == 3.0
    _close(result.loss, math.log1p(math.exp(-3.0)))
    assert result.loss > 0.0


def test_tv04_equal_scores_swap_and_large_margins() -> None:
    equal = estimate_dpo_loss(
        {
            "preferred_policy": [-0.5],
            "preferred_reference": [-0.5],
            "dispreferred_policy": [-0.5],
            "dispreferred_reference": [-0.5],
            "beta": 1.0,
        }
    )
    assert equal.delta == 0.0 and equal.z == 0.0
    _close(equal.loss, math.log(2.0))
    swapped = estimate_dpo_loss(
        {
            "preferred_policy": [-2.0],
            "preferred_reference": [-1.5],
            "dispreferred_policy": [-0.5, -1.5],
            "dispreferred_reference": [-1.0, -2.0],
            "beta": 2.0,
        }
    )
    assert swapped.delta == -1.5 and swapped.z == -3.0
    _close(swapped.loss, 3.0 + math.log1p(math.exp(-3.0)))
    wide = estimate_dpo_loss(
        {
            "preferred_policy": [0.0],
            "preferred_reference": [-1000.0],
            "dispreferred_policy": [-1000.0],
            "dispreferred_reference": [0.0],
            "beta": 1.0,
        }
    )
    assert wide.z == 2000.0 and wide.loss == 0.0
    negative = estimate_dpo_loss(
        {
            "preferred_policy": [-1000.0],
            "preferred_reference": [0.0],
            "dispreferred_policy": [0.0],
            "dispreferred_reference": [-1000.0],
            "beta": 1.0,
        }
    )
    assert negative.z == -2000.0 and negative.loss == 2000.0
    zeros = estimate_dpo_loss(
        {
            "preferred_policy": [0.0, 0.0],
            "preferred_reference": [0.0, 0.0],
            "dispreferred_policy": [0.0],
            "dispreferred_reference": [0.0],
            "beta": 1.0,
        }
    )
    assert zeros.delta == 0.0 and zeros.loss > 0.0


def test_tv04_rejects_malformed_values_before_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> float:
        raise AssertionError("loss evaluation must not run")

    monkeypatch.setattr("utm_lab.estimates.dpo_loss._loss", fail)
    experiment = descriptor()
    cases = [
        (_pair(preferred_policy=[]), "preferred_policy requires a nonempty list"),
        (_pair(preferred_policy=None), "preferred_policy rejects explicit null"),
        (_pair(preferred_policy="no"), "preferred_policy requires a list"),
        (_pair(preferred_policy=[-1]), "preferred_policy must be floats"),
        (_pair(preferred_policy=[True]), "preferred_policy must be floats"),
        (_pair(preferred_policy=[0.5]), "preferred_policy must be nonpositive"),
        (_pair(preferred_policy=[float("nan")]), "preferred_policy rejects nonfinite"),
        (_pair(preferred_policy=[float("inf")]), "preferred_policy rejects nonfinite"),
        (_pair(beta=True), "beta requires a float"),
        (_pair(beta=2), "beta requires a float"),
        (_pair(beta=0.0), "beta must be positive"),
        (_pair(beta=float("-inf")), "beta rejects nonfinite"),
        (
            _pair(preferred_reference=[-1.0]),
            "preferred policy and reference lengths differ",
        ),
        (
            _pair(dispreferred_reference=[-1.5, -0.5]),
            "dispreferred policy and reference lengths differ",
        ),
    ]
    for payload, message in cases:
        with pytest.raises(ContractViolation, match=message):
            resolve_dpo_loss(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_dpo_loss(payload)


def test_tv04_accepts_and_rejects_declared_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> float:
        raise AssertionError("loss evaluation must not run")

    monkeypatch.setattr("utm_lab.estimates.dpo_loss._loss", fail)
    experiment = descriptor()
    zeros = {
        "preferred_policy": [0.0],
        "preferred_reference": [0.0],
        "dispreferred_policy": [0.0],
        "dispreferred_reference": [0.0],
        "beta": 1.0,
    }
    admitted = [
        {**zeros, "preferred_policy": [0.0] * 3, "preferred_reference": [0.0] * 3},
        {
            "preferred_policy": [0.0] * 2,
            "preferred_reference": [0.0] * 2,
            "dispreferred_policy": [0.0] * 2,
            "dispreferred_reference": [0.0] * 2,
            "beta": 1.0,
        },
        {**zeros, "preferred_policy": [-1000.0], "preferred_reference": [-1000.0]},
        {**zeros, "beta": 4.0},
        {**zeros, "preferred_policy": [-1000.0, -1000.0], "preferred_reference": [0.0, 0.0]},
        {
            "preferred_policy": [0.0],
            "preferred_reference": [-1000.0],
            "dispreferred_policy": [-1000.0],
            "dispreferred_reference": [0.0],
            "beta": 1.0,
        },
        {
            "preferred_policy": [0.0] * 2,
            "preferred_reference": [0.0] * 2,
            "dispreferred_policy": [0.0] * 2,
            "dispreferred_reference": [0.0] * 2,
            "beta": 3.0,
        },
    ]
    for payload in admitted:
        resolve_dpo_loss(experiment, payload)
    rejected = [
        (
            {**zeros, "preferred_policy": [0.0] * 4, "preferred_reference": [0.0] * 4},
            "response length exceeds",
        ),
        (
            {
                "preferred_policy": [0.0] * 3,
                "preferred_reference": [0.0] * 3,
                "dispreferred_policy": [0.0] * 2,
                "dispreferred_reference": [0.0] * 2,
                "beta": 1.0,
            },
            "aggregate response length exceeds",
        ),
        ({**zeros, "preferred_policy": [-1001.0]}, "log-probability magnitude exceeds"),
        ({**zeros, "beta": 5.0}, "beta exceeds"),
        (
            {**zeros, "preferred_policy": [-1000.0] * 3, "preferred_reference": [0.0] * 3},
            "response sum exceeds",
        ),
        (
            {
                "preferred_policy": [0.0, 0.0],
                "preferred_reference": [-1000.0, -1000.0],
                "dispreferred_policy": [-1000.0, -1000.0],
                "dispreferred_reference": [0.0, 0.0],
                "beta": 1.0,
            },
            "preference margin exceeds",
        ),
        (
            {
                "preferred_policy": [0.0],
                "preferred_reference": [-1000.0],
                "dispreferred_policy": [-1000.0],
                "dispreferred_reference": [0.0],
                "beta": 2.0,
            },
            "scaled margin exceeds",
        ),
        (
            {
                "preferred_policy": [0.0] * 2,
                "preferred_reference": [0.0] * 2,
                "dispreferred_policy": [0.0] * 2,
                "dispreferred_reference": [0.0] * 2,
                "beta": 4.0,
            },
            "serialized preference exceeds",
        ),
        (
            {**zeros, "preferred_policy": [0.0, 0.0], "preferred_reference": [0.0, 0.0], "beta": 4.0},
            "preference work exceeds",
        ),
    ]
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve_dpo_loss(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_dpo_loss(payload)
