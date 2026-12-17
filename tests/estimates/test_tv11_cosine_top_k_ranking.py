"""Independent fixtures for exhaustive cosine top-k ranking."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import cosine_top_k_ranking as ranking
from utm_lab.estimates.cosine_top_k_ranking import estimate_cosine_ranking

_QUERY = [1, 0]
_IDS = ["tilted", "aligned_b", "opposite", "aligned_a", "orthogonal"]
_VECTORS = [[3, 4], [2, 0], [-1, 0], [1, 0], [0, 2]]
_TOLERANCE = 1e-12


def _raw(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "query": list(_QUERY),
        "candidate_ids": list(_IDS),
        "candidate_vectors": [list(vector) for vector in _VECTORS],
        "k": 3,
    }
    values.update(overrides)
    return values


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _dot(left: list[int], right: list[int]) -> int:
    return sum(one * other for one, other in zip(left, right, strict=True))


def test_cosine_order_differs_from_raw_dots_and_keeps_the_top_three() -> None:
    result = estimate_cosine_ranking(_raw(k=5))
    assert [row.candidate_id for row in result.rows] == [
        "aligned_b",
        "aligned_a",
        "tilted",
        "orthogonal",
        "opposite",
    ]
    assert [row.rank for row in result.rows] == [1, 2, 3, 4, 5]
    expected = {
        "aligned_b": 1.0,
        "aligned_a": 1.0,
        "tilted": 3 / 5,
        "orthogonal": 0.0,
        "opposite": -1.0,
    }
    for row in result.rows:
        assert _close(row.cosine, expected[row.candidate_id])
        assert type(row.cosine) is float
    assert result.rows[0].cosine == result.rows[1].cosine
    assert result.rows[-1].cosine < 0
    top = estimate_cosine_ranking(_raw())
    assert [row.candidate_id for row in top.rows] == ["aligned_b", "aligned_a", "tilted"]
    assert (top.candidate_count, top.scored_count, top.returned_count) == (5, 5, 3)
    dots = {name: _dot(_QUERY, vector) for name, vector in zip(_IDS, _VECTORS, strict=True)}
    assert dots["tilted"] > dots["aligned_b"]
    assert dots["tilted"] > dots["aligned_a"]
    assert top.rows[0].candidate_id == "aligned_b"


def test_rescaling_empty_input_and_stable_ties() -> None:
    original = estimate_cosine_ranking(_raw(k=5))
    scaled_query = estimate_cosine_ranking(_raw(query=[2, 0], k=5))
    scaled_vectors = [list(vector) for vector in _VECTORS]
    scaled_vectors[1] = [6, 0]
    scaled_candidate = estimate_cosine_ranking(_raw(candidate_vectors=scaled_vectors, k=5))
    for left, middle, right in zip(original.rows, scaled_query.rows, scaled_candidate.rows, strict=True):
        assert left.candidate_id == middle.candidate_id == right.candidate_id
        assert _close(left.cosine, middle.cosine)
        assert _close(left.cosine, right.cosine)
    tied = estimate_cosine_ranking(
        _raw(
            candidate_ids=["z", "a"],
            candidate_vectors=[[2, 0], [4, 0]],
            k=2,
        )
    )
    assert [row.candidate_id for row in tied.rows] == ["z", "a"]
    assert tied.rows[0].cosine == tied.rows[1].cosine
    empty = estimate_cosine_ranking(
        _raw(candidate_ids=[], candidate_vectors=[], k=4)
    )
    assert empty.rows == ()
    assert (empty.candidate_count, empty.scored_count, empty.returned_count) == (0, 0, 0)
    wide_k = estimate_cosine_ranking(_raw(k=6))
    assert wide_k.returned_count == 5
    assert [row.rank for row in wide_k.rows] == [1, 2, 3, 4, 5]


def test_bounds_admit_the_boundary_and_reject_before_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(ranking, "rank_candidates", lambda *_args: calls.append(1))
    rejected = (
        _raw(query=[]),
        _raw(query=[0, 0], candidate_ids=[], candidate_vectors=[]),
        _raw(query=[0, 0], candidate_ids=["a"], candidate_vectors=[[1, 0]]),
        _raw(candidate_vectors=[[3, 4], [2, 0], [-1, 0], [1, 0], [0, 0]]),
        _raw(candidate_ids=["tilted", "aligned_b", "opposite", "aligned_a", "tilted"]),
        _raw(query=[1], candidate_vectors=[[1]]),
        _raw(query=[True, False]),
        _raw(query=[1.0, 0.0]),
        _raw(query=["1", "0"]),
        _raw(k=0),
        _raw(k=-1),
        _raw(k=True),
        _raw(k=7),
        _raw(query=[1, 0, 0, 0, 0], candidate_ids=["a"], candidate_vectors=[[1, 0, 0, 0, 0]]),
        _raw(query=[9], candidate_ids=["a"], candidate_vectors=[[1]]),
        _raw(query=[1], candidate_ids=list("abcdefg"), candidate_vectors=[[1]] * 7, k=1),
        _raw(query=[1], candidate_ids=["abcdefghijklm"], candidate_vectors=[[1]], k=1),
        _raw(query=[8, 8, 0, 0], candidate_ids=["a"], candidate_vectors=[[1, 0, 0, 0]], k=1),
        _raw(
            query=[1, 0, 0, 0],
            candidate_ids=list("abcde"),
            candidate_vectors=[[1, 0, 0, 0]] * 5,
            k=1,
        ),
        _raw(
            query=[1],
            candidate_ids=[f"n{index:07d}" for index in range(6)],
            candidate_vectors=[[1]] * 6,
            k=1,
        ),
        {**_raw(), "retry": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_cosine_ranking(values)
    assert calls == []
    monkeypatch.undo()
    width = estimate_cosine_ranking(
        _raw(query=[1, 0, 0, 0], candidate_ids=["a"], candidate_vectors=[[1, 0, 0, 0]], k=1)
    )
    magnitude = estimate_cosine_ranking(_raw(query=[8], candidate_ids=["a"], candidate_vectors=[[8]], k=1))
    counted = estimate_cosine_ranking(
        _raw(query=[1], candidate_ids=list("abcdef"), candidate_vectors=[[1]] * 6, k=1)
    )
    named = estimate_cosine_ranking(
        _raw(query=[1], candidate_ids=["abcdefghijkl"], candidate_vectors=[[1]], k=1)
    )
    arithmetic = estimate_cosine_ranking(
        _raw(query=[8, 0, 0, 0], candidate_ids=["a"], candidate_vectors=[[8, 0, 0, 0]], k=1)
    )
    worked = estimate_cosine_ranking(
        _raw(
            query=[1, 0, 0, 0],
            candidate_ids=list("abcd"),
            candidate_vectors=[[1, 0, 0, 0]] * 4,
            k=1,
        )
    )
    serialized = estimate_cosine_ranking(
        _raw(
            query=[1],
            candidate_ids=[f"n{index:06d}" for index in range(6)],
            candidate_vectors=[[1]] * 6,
            k=6,
        )
    )
    assert width.candidate_count == 1
    assert magnitude.rows[0].cosine == 1.0
    assert counted.candidate_count == 6 and counted.returned_count == 1
    assert len(named.candidate_ids[0]) == 12
    assert arithmetic.rows[0].cosine == 1.0
    assert worked.candidate_count * len(worked.query) == 16
    assert serialized.returned_count + sum(len(item) for item in serialized.candidate_ids) == 48
    assert estimate_cosine_ranking(_raw()) == estimate_cosine_ranking(_raw())
