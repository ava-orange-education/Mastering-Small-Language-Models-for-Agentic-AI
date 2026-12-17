"""Independent fixed-compute fixtures. Expected values are not estimator calls."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.fixed_compute import estimate_fixed_compute

_RELATIVE = 1e-12
_ABSOLUTE = 0


def _close(actual: object, expected: float) -> None:
    assert type(actual) is float
    assert math.isclose(actual, expected, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE)


def _sweep(raw: dict[str, object]) -> tuple[tuple[object, ...], tuple[object, ...]]:
    estimate = estimate_fixed_compute(raw)
    table = estimate.outputs[0].table
    assert table is not None
    counts = tuple(row[0].value for row in table.rows)
    tokens = tuple(row[1].value for row in table.rows)
    assert counts == estimate.parameter_counts
    assert all(type(count) is int for count in counts)
    return counts, tokens


def test_tv03_ordered_sweep_keeps_exact_token_counts() -> None:
    counts, tokens = _sweep(
        {
            "compute_flops": 24000.0,
            "flops_per_parameter_token": 3.0,
            "parameter_counts": [20, 40],
        }
    )
    assert counts == (20, 40)
    _close(tokens[0], 400.0)
    _close(tokens[1], 200.0)
    estimate = estimate_fixed_compute(
        {
            "compute_flops": 24000.0,
            "flops_per_parameter_token": 3.0,
            "parameter_counts": [20, 40],
        }
    )
    assert estimate.intersection_parameter_count is None
    assert estimate.intersection_training_tokens is None
    assert [item.output_id for item in estimate.outputs] == ["allocation_sweep"]
    assert estimate.label == "analytical fixed-compute allocation estimate"


def test_tv03_ratio_adds_a_separate_intersection() -> None:
    estimate = estimate_fixed_compute(
        {
            "compute_flops": 24000.0,
            "flops_per_parameter_token": 3.0,
            "parameter_counts": [20, 40],
            "tokens_per_parameter": 20.0,
        }
    )
    _close(estimate.intersection_parameter_count, 20.0)
    _close(estimate.intersection_training_tokens, 400.0)
    assert [item.output_id for item in estimate.outputs] == [
        "allocation_sweep",
        "intersection_parameter_count",
        "intersection_training_tokens",
    ]
    counts, tokens = _sweep(
        {
            "compute_flops": 24000.0,
            "flops_per_parameter_token": 3.0,
            "parameter_counts": [20, 40],
            "tokens_per_parameter": 20.0,
        }
    )
    assert counts == (20, 40)
    _close(tokens[0], 400.0)
    _close(tokens[1], 200.0)


def test_tv03_fractional_token_count_is_retained() -> None:
    counts, tokens = _sweep(
        {
            "compute_flops": 120.0,
            "flops_per_parameter_token": 3.0,
            "parameter_counts": [7],
        }
    )
    assert counts == (7,)
    _close(tokens[0], 40 / 7)
    assert math.modf(tokens[0])[0] != 0.0


def test_tv03_nonsquare_intersection_meets_the_constraint() -> None:
    estimate = estimate_fixed_compute(
        {
            "compute_flops": 210.0,
            "flops_per_parameter_token": 3.0,
            "parameter_counts": [1],
            "tokens_per_parameter": 2.0,
        }
    )
    parameter_count = estimate.intersection_parameter_count
    training_tokens = estimate.intersection_training_tokens
    assert type(parameter_count) is float
    assert type(training_tokens) is float
    assert math.modf(parameter_count)[0] != 0.0
    assert math.modf(training_tokens)[0] != 0.0
    assert math.isclose(3.0 * parameter_count * training_tokens, 210.0, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE)
    assert math.isclose(training_tokens / parameter_count, 2.0, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE)


@pytest.mark.parametrize(
    "overrides",
    [
        {"tokens_per_parameter": 0.0},
        {"tokens_per_parameter": -2.0},
        {"tokens_per_parameter": float("nan")},
        {"tokens_per_parameter": float("inf")},
        {"tokens_per_parameter": True},
        {"tokens_per_parameter": "2"},
        {"tokens_per_parameter": None},
    ],
)
def test_tv03_invalid_ratio_is_rejected(overrides: dict[str, object]) -> None:
    raw = {
        "compute_flops": 210.0,
        "flops_per_parameter_token": 3.0,
        "parameter_counts": [1],
    }
    raw.update(overrides)
    with pytest.raises(ContractViolation) as caught:
        estimate_fixed_compute(raw)
    assert caught.value.code == "INVALID_PARAMETER"


@pytest.mark.parametrize(
    "overrides",
    [
        {"compute_flops": True},
        {"compute_flops": "24000"},
        {"compute_flops": None},
        {"compute_flops": 24000},
        {"compute_flops": 0.0},
        {"compute_flops": -24000.0},
        {"compute_flops": float("nan")},
        {"compute_flops": float("inf")},
        {"flops_per_parameter_token": True},
        {"flops_per_parameter_token": "3"},
        {"flops_per_parameter_token": None},
        {"parameter_counts": [20.0, 40]},
        {"parameter_counts": [True]},
        {"parameter_counts": ["20"]},
        {"parameter_counts": [0]},
        {"parameter_counts": [-1]},
        {"parameter_counts": [10**18 + 1]},
        {"parameter_counts": []},
    ],
)
def test_tv03_strict_domain_rejects_malformed_inputs(overrides: dict[str, object]) -> None:
    raw = {
        "compute_flops": 24000.0,
        "flops_per_parameter_token": 3.0,
        "parameter_counts": [20, 40],
    }
    raw.update(overrides)
    with pytest.raises(ContractViolation) as caught:
        estimate_fixed_compute(raw)
    assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_one_point_and_maximum_sweep_are_accepted() -> None:
    counts, tokens = _sweep(
        {
            "compute_flops": 3.0,
            "flops_per_parameter_token": 1.0,
            "parameter_counts": [1],
        }
    )
    assert counts == (1,)
    _close(tokens[0], 3.0)
    maximum = [1] * 32
    counts, tokens = _sweep(
        {
            "compute_flops": 3.0,
            "flops_per_parameter_token": 1.0,
            "parameter_counts": maximum,
        }
    )
    assert counts == tuple(maximum)
    assert len(tokens) == 32
    assert all(math.isclose(token, 3.0, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE) for token in tokens)


def test_tv03_oversized_sweep_and_unsupported_arithmetic_are_rejected() -> None:
    with pytest.raises(ContractViolation, match="length bound") as oversized:
        estimate_fixed_compute(
            {
                "compute_flops": 3.0,
                "flops_per_parameter_token": 1.0,
                "parameter_counts": [1] * 33,
            }
        )
    assert oversized.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="supported domain") as overflow:
        estimate_fixed_compute(
            {
                "compute_flops": 1.0,
                "flops_per_parameter_token": 1e308,
                "parameter_counts": [10**18],
            }
        )
    assert overflow.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="underflowed") as underflow:
        estimate_fixed_compute(
            {
                "compute_flops": 1e-320,
                "flops_per_parameter_token": 1.0,
                "parameter_counts": [10**18],
            }
        )
    assert underflow.value.code == "INVALID_PARAMETER"
