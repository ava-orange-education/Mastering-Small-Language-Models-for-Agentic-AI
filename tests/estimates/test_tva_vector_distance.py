"""L2 norm, Euclidean distance, cosine, and the zero-vector boundary."""

import math

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import VECTOR_EXPERIMENT_ID
from utm_lab.estimates.vector_distance_and_angle import (
    COMPARISON_TOLERANCE,
    estimate_vector_distance,
    resolve_vector_distance,
)

_REFERENCE = (
    "24|25|25|2|5.0|5.0|1.4142135623730951|0.96|"
    "0.040000000000000036|0.283794109208328"
)


def _pair(u, v):
    return {"u": u, "v": v}


def _cell(result, output_id):
    table = {item.output_id: item for item in result.outputs}[output_id].table
    return table.rows[0][0]


def _close(left: float, right: float) -> bool:
    return abs(left - right) <= COMPARISON_TOLERANCE


def test_reference_pair_keeps_exact_products_and_the_cosine() -> None:
    u = [3, 4]
    v = [4, 3]
    result = estimate_vector_distance(_pair(u, v))
    assert u == [3, 4] and v == [4, 3]
    assert result.dot_product == 24
    assert (result.norm_u_squared, result.norm_v_squared, result.distance_squared) == (25, 25, 2)
    assert result.norm_u == 5.0 and result.norm_v == 5.0
    assert result.distance == math.sqrt(2)
    assert result.cosine is not None and _close(result.cosine, 24 / 25)
    assert result.cosine_dissimilarity is not None and _close(result.cosine_dissimilarity, 1 - 24 / 25)
    assert result.angle_radians is not None and _close(result.angle_radians, math.acos(24 / 25))
    assert result.evidence == _REFERENCE
    assert COMPARISON_TOLERANCE == 1e-12


def test_identical_opposite_and_orthogonal_angles() -> None:
    same = estimate_vector_distance(_pair([3, 4], [3, 4]))
    assert same.distance == 0.0
    assert same.cosine == 1.0
    assert same.cosine_dissimilarity == 0.0 and same.angle_radians == 0.0
    assert type(same.cosine_dissimilarity) is float and type(same.angle_radians) is float
    assert _cell(same, "angle_radians").state == "finite"
    assert _cell(same, "angle_radians").value == 0.0

    opposite = estimate_vector_distance(_pair([3, 4], [-3, -4]))
    assert opposite.dot_product == -25 and opposite.distance_squared == 100
    assert opposite.cosine == -1.0 and opposite.cosine_dissimilarity == 2.0
    assert opposite.angle_radians is not None and _close(opposite.angle_radians, math.pi)

    orthogonal = estimate_vector_distance(_pair([1, 0], [0, 1]))
    assert orthogonal.dot_product == 0 and orthogonal.cosine == 0.0
    assert orthogonal.cosine_dissimilarity == 1.0
    assert orthogonal.angle_radians is not None and _close(orthogonal.angle_radians, math.pi / 2)


def test_zero_vectors_preserve_finite_distance_and_hide_the_angle() -> None:
    one = estimate_vector_distance(_pair([0, 0], [3, 4]))
    assert one.dot_product == 0 and one.norm_u == 0.0 and one.norm_v == 5.0
    assert one.distance == 5.0 and one.distance_squared == 25
    assert one.cosine is None and one.cosine_dissimilarity is None and one.angle_radians is None
    assert _cell(one, "cosine").state == "unavailable"
    assert _cell(one, "cosine").reason_code == "zero_vector"
    assert _cell(one, "angle_radians") != _cell(
        estimate_vector_distance(_pair([3, 4], [3, 4])),
        "angle_radians",
    )
    both = estimate_vector_distance(_pair([0, 0], [0, 0]))
    assert both.norm_u == 0.0 and both.norm_v == 0.0 and both.distance == 0.0
    assert type(both.distance) is float
    assert both.cosine is None
    assert both.evidence.endswith("zero_vector|zero_vector|zero_vector")


def test_symmetry_collinearity_triangle_and_exact_bounds() -> None:
    forward = estimate_vector_distance(_pair([3, 4], [4, 3]))
    backward = estimate_vector_distance(_pair([4, 3], [3, 4]))
    assert forward.dot_product == backward.dot_product
    assert forward.distance == backward.distance and forward.cosine == backward.cosine
    assert forward.norm_u == backward.norm_v and forward.norm_v == backward.norm_u

    collinear = estimate_vector_distance(_pair([1, 0], [2, 0]))
    assert collinear.cosine_dissimilarity == 0.0
    assert collinear.distance == 1.0
    assert _cell(collinear, "cosine_dissimilarity").state == "finite"

    x = estimate_vector_distance(_pair([1, 0], [1, 1]))
    y = estimate_vector_distance(_pair([1, 1], [0, 1]))
    z = estimate_vector_distance(_pair([1, 0], [0, 1]))
    assert z.distance <= x.distance + y.distance + COMPARISON_TOLERANCE
    assert x.cosine_dissimilarity is not None
    assert y.cosine_dissimilarity is not None
    assert z.cosine_dissimilarity is not None
    assert z.cosine_dissimilarity > x.cosine_dissimilarity + y.cosine_dissimilarity

    wide = [100, -100, 100, -100, 100, -100, 100, -100]
    bounded = estimate_vector_distance(_pair(wide, [-100, 100, -100, 100, -100, 100, -100, 100]))
    assert bounded.dot_product == -80000
    assert bounded.norm_u_squared == 80000 and bounded.distance_squared == 320000
    assert len(bounded.u) == 8
    single = estimate_vector_distance(_pair([100], [-100]))
    assert single.dot_product == -10000 and single.cosine == -1.0


def test_reentry_accepts_the_resolved_dimension() -> None:
    experiment = next(
        item for item in load_catalog().discover() if item.experiment_id == VECTOR_EXPERIMENT_ID
    )
    resolved = resolve_vector_distance(experiment, _pair([3, 4], [4, 3]))
    assert resolve_vector_distance(experiment, resolved) == resolved
    with pytest.raises(ContractViolation, match="dimension does not match"):
        resolve_vector_distance(experiment, {"u": [3, 4], "v": [4, 3], "dimension": 1})


def test_preflight_rejects_the_complete_input_before_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.vector_distance_and_angle.evaluate_vector_distance",
        rejected,
    )
    payloads = [
        {"u": [3, 4]},
        _pair([], [1]),
        _pair([1, 2], [1]),
        _pair([1, 2], [1, True]),
        _pair([1, 2], [1, 1.0]),
        _pair([1, 2], [1, "2"]),
        _pair([1, 2], [4, 101]),
        _pair([-101], [0]),
        _pair([0] * 9, [0] * 9),
        _pair("34", "43"),
        {**_pair([1], [1]), "note": "extra"},
        _pair(None, [1]),
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_vector_distance(payload)
    assert calls == []
