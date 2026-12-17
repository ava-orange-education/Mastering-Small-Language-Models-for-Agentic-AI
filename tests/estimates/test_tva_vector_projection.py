"""Exact projection, residual, and signed scalar component."""

import math
from fractions import Fraction

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import PROJECTION_EXPERIMENT_ID
from utm_lab.estimates.vector_projection_and_residual import (
    COMPARISON_TOLERANCE,
    estimate_vector_projection,
    resolve_vector_projection,
)


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=COMPARISON_TOLERANCE, abs_tol=COMPARISON_TOLERANCE)


def _sums(result) -> bool:
    for item, projected, remainder in zip(result.x, result.projection, result.residual, strict=True):
        total = Fraction(projected[0], projected[1]) + Fraction(remainder[0], remainder[1])
        if total != item:
            return False
    return True


def _orthogonal(result) -> bool:
    total = sum(
        Fraction(numerator, denominator) * direction
        for (numerator, denominator), direction in zip(result.residual, result.direction, strict=True)
    )
    return total == 0


def test_reference_projection_has_an_integer_coefficient() -> None:
    x = [3, 4]
    direction = [2, 1]
    result = estimate_vector_projection({"x": x, "direction": direction})
    assert x == [3, 4] and direction == [2, 1]
    assert result.dot_product == 10 and result.squared_norm == 5
    assert result.coefficient == (2, 1)
    assert result.projection == ((4, 1), (2, 1))
    assert result.residual == ((-1, 1), (2, 1))
    assert _close(result.signed_component, 2 * math.sqrt(5))
    assert type(result.signed_component) is float
    assert _sums(result) and _orthogonal(result)
    assert result.evidence.startswith("10|5|2/1|")
    assert result.evidence.endswith("|4/1,2/1|-1/1,2/1")


def test_rational_rescaling_unit_orthogonal_and_zero_input() -> None:
    half = estimate_vector_projection({"x": [1, 0], "direction": [1, 1]})
    assert half.coefficient == (1, 2)
    assert half.projection == ((1, 2), (1, 2))
    assert half.residual == ((1, 2), (-1, 2))
    assert _close(half.signed_component, 1 / math.sqrt(2))
    assert _sums(half) and _orthogonal(half)
    base = estimate_vector_projection({"x": [3, 4], "direction": [2, 1]})
    positive = estimate_vector_projection({"x": [3, 4], "direction": [4, 2]})
    negative = estimate_vector_projection({"x": [3, 4], "direction": [-2, -1]})
    assert positive.projection == base.projection and positive.residual == base.residual
    assert negative.projection == base.projection and negative.residual == base.residual
    assert _close(positive.signed_component, base.signed_component)
    assert _close(negative.signed_component, -base.signed_component)
    unit = estimate_vector_projection({"x": [3, 4], "direction": [1, 0]})
    assert unit.projection == ((3, 1), (0, 1)) and unit.residual == ((0, 1), (4, 1))
    assert unit.signed_component == 3.0
    orthogonal = estimate_vector_projection({"x": [1, -2], "direction": [2, 1]})
    assert orthogonal.dot_product == 0 and orthogonal.coefficient == (0, 1)
    assert orthogonal.projection == ((0, 1), (0, 1))
    assert orthogonal.residual == ((1, 1), (-2, 1))
    assert orthogonal.signed_component == 0.0
    zero = estimate_vector_projection({"x": [0, 0], "direction": [2, 1]})
    assert zero.dot_product == 0 and zero.squared_norm == 5
    assert zero.projection == ((0, 1), (0, 1))
    assert zero.residual == ((0, 1), (0, 1))
    assert zero.signed_component == 0.0 and type(zero.signed_component) is float


def test_bounds_and_reentry() -> None:
    wide = [-100] * 8
    result = estimate_vector_projection({"x": wide, "direction": [100] * 8})
    assert result.dot_product == -80000 and result.squared_norm == 80000
    assert result.coefficient == (-1, 1)
    assert result.projection == ((-100, 1),) * 8
    assert result.residual == ((0, 1),) * 8
    ends = estimate_vector_projection({"x": [-100], "direction": [100]})
    assert ends.coefficient == (-1, 1) and ends.projection == ((-100, 1),)
    assert estimate_vector_projection({"x": [100], "direction": [-100]}).residual == ((0, 1),)
    experiment = next(
        item
        for item in load_catalog().discover()
        if item.experiment_id == PROJECTION_EXPERIMENT_ID
    )
    resolved = resolve_vector_projection(experiment, {"x": [3, 4], "direction": [2, 1]})
    assert resolve_vector_projection(experiment, resolved) == resolved


def test_preflight_rejects_invalid_vectors_before_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.vector_projection_and_residual.evaluate_vector_projection",
        rejected,
    )
    payloads = [
        {},
        {"x": [1], "direction": [1], "note": "extra"},
        {"x": [True], "direction": [1]},
        {"x": [1.0], "direction": [1]},
        {"x": ["1"], "direction": [1]},
        {"x": [101], "direction": [1]},
        {"x": [1], "direction": [-101]},
        {"x": [1, 2], "direction": [1]},
        {"x": [], "direction": []},
        {"x": [1] * 9, "direction": [1] * 9},
        {"x": [1, 0], "direction": [0, 0]},
        {"x": [0], "direction": [0]},
        {"x": None, "direction": [1]},
        {"direction": [1]},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_vector_projection(payload)
    assert calls == []
