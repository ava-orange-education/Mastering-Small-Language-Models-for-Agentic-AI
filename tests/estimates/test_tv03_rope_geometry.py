"""Independent RoPE fixtures. Expected scores are not estimator calls."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import rope_geometry
from utm_lab.estimates.rope_geometry import estimate_rope_geometry

_RELATIVE = 1e-12
_ABSOLUTE = 1e-12
_U = [1, 0]
_V = [0, 1]


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE)


def _request(
    query_position: int,
    key_position: int,
    *,
    u: list[object] | None = None,
    v: list[object] | None = None,
) -> dict[str, object]:
    return {
        "u": _U if u is None else u,
        "v": _V if v is None else v,
        "query_position": query_position,
        "key_position": key_position,
    }


@pytest.mark.parametrize(
    ("query_position", "key_position", "offset", "expected"),
    [
        (0, 1, 1, -math.sin(1.0)),
        (3, 4, 1, -math.sin(1.0)),
        (1, 0, -1, math.sin(1.0)),
        (3, 3, 0, 0.0),
    ],
)
def test_tv03_rope_scores_match_the_independent_offset(
    query_position: int,
    key_position: int,
    offset: int,
    expected: float,
) -> None:
    estimate = estimate_rope_geometry(_request(query_position, key_position))
    assert estimate.position_offset == offset
    assert estimate.vector_width == 2
    assert len(estimate.frequencies) == 1
    _close(estimate.absolute_position_score, expected)
    _close(estimate.relative_position_score, expected)


def test_tv03_width_four_uses_adjacent_pairs() -> None:
    estimate = estimate_rope_geometry(
        _request(1, 1, u=[0, 0, 1, 0], v=[0, 0, 0, 1])
    )
    assert len(estimate.frequencies) == 2
    _close(estimate.frequencies[0], 1.0)
    _close(estimate.frequencies[1], 0.01)
    assert estimate.rotated_query[0] == 0.0
    assert estimate.rotated_query[1] == 0.0
    _close(estimate.rotated_query[2], math.cos(0.01))
    _close(estimate.rotated_query[3], math.sin(0.01))


def test_tv03_zero_position_preserves_coordinates_and_rotation_preserves_norm() -> None:
    query = [3.0, -2.0]
    key = [0.5, 4.0]
    preserved = estimate_rope_geometry(_request(0, 0, u=query, v=key))
    assert preserved.rotated_query == tuple(query)
    assert preserved.rotated_key == tuple(key)
    moved = estimate_rope_geometry(_request(2, 5, u=query, v=key))
    _close(math.hypot(*moved.rotated_query), math.hypot(*query))
    _close(math.hypot(*moved.rotated_key), math.hypot(*key))


def test_tv03_common_shift_preserves_both_scores() -> None:
    earlier = estimate_rope_geometry(_request(0, 1))
    shifted = estimate_rope_geometry(_request(3, 4))
    assert earlier.position_offset == shifted.position_offset == 1
    _close(earlier.absolute_position_score, shifted.absolute_position_score)
    _close(earlier.relative_position_score, shifted.relative_position_score)
    _close(earlier.absolute_position_score, -math.sin(1.0))
    _close(shifted.relative_position_score, -math.sin(1.0))


def test_tv03_rope_accepts_the_declared_boundaries_and_rejects_the_next_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}
    original = rope_geometry._evaluate

    def _counted(*args: object, **kwargs: object) -> object:
        calls["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(rope_geometry, "_evaluate", _counted)
    assert 3 * 8 + 2 * 8 + 8 // 2 == 44
    wide = [1.0] * 8
    accepted = estimate_rope_geometry(_request(0, 0, u=wide, v=wide))
    assert accepted.vector_width == 8
    assert len(accepted.frequencies) == 4
    assert calls["count"] == 1
    at_position = estimate_rope_geometry(_request(4096, 4096))
    assert at_position.position_offset == 0
    at_magnitude = estimate_rope_geometry(_request(0, 0, u=[1_000_000, 0], v=[0, 1]))
    assert at_magnitude.rotated_query[0] == 1_000_000.0
    calls["count"] = 0
    with pytest.raises(ContractViolation, match="rope work") as work:
        estimate_rope_geometry(_request(0, 0, u=[1.0] * 12, v=[1.0] * 12))
    assert work.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="vector width") as width:
        estimate_rope_geometry(_request(0, 0, u=[1.0] * 18, v=[1.0] * 18))
    assert width.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="above its maximum") as position:
        estimate_rope_geometry(_request(0, 4097))
    assert position.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="supported domain") as magnitude:
        estimate_rope_geometry(_request(0, 0, u=[1_000_001, 0], v=[0, 1]))
    assert magnitude.value.code == "INVALID_PARAMETER"
    assert calls["count"] == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"u": []},
        {"u": [1, 0, 0], "v": [0, 1, 0]},
        {"u": [1, 0, 0]},
        {"v": [0, 1, 0]},
        {"u": True},
        {"u": ["1", "0"]},
        {"u": [True, False]},
        {"u": None},
        {"v": [float("nan"), 1]},
        {"v": [float("inf"), 1]},
        {"query_position": -1},
        {"key_position": 1.0},
        {"query_position": True},
        {"key_position": None},
    ],
)
def test_tv03_rope_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    values = _request(0, 1)
    values.update(overrides)
    with pytest.raises(ContractViolation) as caught:
        estimate_rope_geometry(values)
    assert caught.value.code == "INVALID_PARAMETER"
