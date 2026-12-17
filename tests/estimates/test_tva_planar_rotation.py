"""Real-matrix and complex-exponential rotations of one plane vector."""

import math

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import ROTATION_EXPERIMENT_ID
from utm_lab.estimates.planar_rotation_equivalence import (
    agrees,
    estimate_planar_rotation,
    resolve_planar_rotation,
)

_HALF = math.sqrt(2) / 2
_REFERENCE = (
    "90|0.7071067811865476|0.7071067811865476|6.123233995736766e-17|-1.0|1.0|"
    "6.123233995736766e-17|-0.7071067811865476|0.7071067811865476|"
    "-0.7071067811865476|0.7071067811865476|1.0|1.0|"
    "0.7071067811865476|0.7071067811865476"
)


def _turn(vector, angle):
    return {"vector": vector, "angle_deg": angle}


def test_unit_vector_rotates_ninety_degrees_on_both_paths() -> None:
    vector = [_HALF, _HALF]
    result = estimate_planar_rotation(_turn(vector, 90))
    assert vector == [_HALF, _HALF]
    assert agrees(result.matrix_x, -_HALF) and agrees(result.matrix_y, _HALF)
    assert agrees(result.complex_x, -_HALF) and agrees(result.complex_y, _HALF)
    assert agrees(result.input_norm, 1.0) and agrees(result.output_norm, 1.0)
    assert agrees(result.recovered_x, _HALF) and agrees(result.recovered_y, _HALF)
    assert result.evidence == _REFERENCE
    assert result.evidence.startswith("90|")


def test_signed_right_angles_zero_and_full_turns_preserve_the_angle() -> None:
    positive = estimate_planar_rotation(_turn([3, 4], 90))
    negative = estimate_planar_rotation(_turn([3, 4], -90))
    assert agrees(positive.matrix_x, -4.0) and agrees(positive.matrix_y, 3.0)
    assert agrees(negative.matrix_x, 4.0) and agrees(negative.matrix_y, -3.0)
    assert positive.evidence.startswith("90|3|4|")
    assert negative.evidence.startswith("-90|3|4|")
    assert agrees(positive.input_norm, 5.0) and agrees(negative.output_norm, 5.0)

    unchanged = estimate_planar_rotation(_turn([3, 4], 0))
    assert agrees(unchanged.matrix_x, 3.0) and agrees(unchanged.matrix_y, 4.0)
    assert unchanged.evidence.startswith("0|3|4|")
    forward = estimate_planar_rotation(_turn([3, 4], 360))
    backward = estimate_planar_rotation(_turn([3, 4], -360))
    assert agrees(forward.matrix_x, 3.0) and agrees(forward.matrix_y, 4.0)
    assert agrees(backward.matrix_x, 3.0) and agrees(backward.matrix_y, 4.0)
    assert forward.evidence.startswith("360|3|4|")
    assert backward.evidence.startswith("-360|3|4|")


def test_zero_vector_composition_and_exact_bounds() -> None:
    zero = estimate_planar_rotation(_turn([0, 0], 90))
    assert zero.matrix_x == 0.0 and zero.matrix_y == 0.0
    assert zero.complex_x == 0.0 and zero.complex_y == 0.0
    assert zero.input_norm == 0.0 and zero.output_norm == 0.0
    assert zero.recovered_x == 0.0 and zero.recovered_y == 0.0
    first = estimate_planar_rotation(_turn([3, 4], 30))
    second = estimate_planar_rotation(_turn([first.matrix_x, first.matrix_y], 60))
    direct = estimate_planar_rotation(_turn([3, 4], 90))
    assert agrees(second.matrix_x, direct.matrix_x)
    assert agrees(second.matrix_y, direct.matrix_y)
    assert agrees(second.complex_x, direct.complex_x)
    high = estimate_planar_rotation(_turn([-100, 100], 360))
    low = estimate_planar_rotation(_turn([100, -100], -360))
    assert agrees(high.matrix_x, -100.0) and agrees(high.matrix_y, 100.0)
    assert agrees(low.matrix_x, 100.0) and agrees(low.matrix_y, -100.0)
    assert high.evidence.startswith("360|-100|100|")
    assert low.evidence.startswith("-360|100|-100|")


def test_reentry_accepts_the_coordinate_count() -> None:
    experiment = next(
        item for item in load_catalog().discover() if item.experiment_id == ROTATION_EXPERIMENT_ID
    )
    resolved = resolve_planar_rotation(experiment, _turn([3, 4], -90))
    assert resolve_planar_rotation(experiment, resolved) == resolved
    with pytest.raises(ContractViolation, match="coordinate_count does not match"):
        resolve_planar_rotation(experiment, {"vector": [3, 4], "angle_deg": -90, "coordinate_count": 1})


def test_preflight_rejects_malformed_geometry_before_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.planar_rotation_equivalence.evaluate_planar_rotation",
        rejected,
    )
    payloads = [
        {"vector": [1, 0]},
        _turn([1], 90),
        _turn([1, 0, 0], 90),
        _turn([], 0),
        _turn([True, 0], 0),
        _turn([1, 1.0], 90.0),
        _turn([1, "0"], 0),
        _turn([1, float("nan")], 0),
        _turn([1, float("inf")], 0),
        _turn([1, 101], 0),
        _turn([-101, 0], 0),
        _turn([1, 0], 361),
        _turn([1, 0], -361),
        _turn([1, 0], True),
        {**_turn([1, 0], 0), "note": "extra"},
        _turn(None, 0),
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_planar_rotation(payload)
    assert calls == []
