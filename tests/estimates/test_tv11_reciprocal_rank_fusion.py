"""Independent fixtures for reciprocal rank fusion."""

import math
from fractions import Fraction

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import reciprocal_rank_fusion as fusion
from utm_lab.estimates.reciprocal_rank_fusion import estimate_reciprocal_rank_fusion

_LISTS = [["A", "B", "C"], ["B", "D", "A"]]
_TOLERANCE = 1e-12


def _raw(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {"ranked_lists": [list(items) for items in _LISTS], "k": 60}
    values.update(overrides)
    return values


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _expected(lists: list[list[str]], damping: int) -> dict[str, Fraction]:
    scores: dict[str, Fraction] = {}
    for items in lists:
        for rank, identifier in enumerate(items, start=1):
            scores[identifier] = scores.get(identifier, Fraction(0)) + Fraction(1, damping + rank)
    return scores


def test_damped_fusion_matches_exact_fractions_and_contributions() -> None:
    result = estimate_reciprocal_rank_fusion(_raw())
    scores = _expected(_LISTS, 60)
    assert scores["B"] == Fraction(1, 62) + Fraction(1, 61)
    assert scores["A"] == Fraction(1, 61) + Fraction(1, 63)
    assert scores["D"] == Fraction(1, 62)
    assert scores["C"] == Fraction(1, 63)
    assert [row.canonical_id for row in result.rows] == ["B", "A", "D", "C"]
    assert [row.rank for row in result.rows] == [1, 2, 3, 4]
    for row in result.rows:
        assert _close(row.score, float(scores[row.canonical_id]))
        assert type(row.score) is float
    assert (result.list_count, result.placement_count, result.unique_id_count) == (2, 6, 4)
    evidence = {
        row.canonical_id: [(item.list_index, item.rank) for item in row.contributions]
        for row in result.rows
    }
    assert evidence == {
        "B": [(0, 2), (1, 1)],
        "A": [(0, 1), (1, 3)],
        "D": [(1, 2)],
        "C": [(0, 3)],
    }
    undamped = estimate_reciprocal_rank_fusion(_raw(k=0))
    zero = _expected(_LISTS, 0)
    assert zero == {
        "B": Fraction(3, 2),
        "A": Fraction(4, 3),
        "D": Fraction(1, 2),
        "C": Fraction(1, 3),
    }
    assert [row.canonical_id for row in undamped.rows] == ["B", "A", "D", "C"]
    for row in undamped.rows:
        assert _close(row.score, float(zero[row.canonical_id]))


def test_ties_list_order_and_empty_collections() -> None:
    tied_lists = [["z", "a"], ["a", "z"]]
    tied = estimate_reciprocal_rank_fusion(_raw(ranked_lists=tied_lists, k=0))
    tied_scores = _expected(tied_lists, 0)
    assert tied_scores["a"] == tied_scores["z"] == Fraction(3, 2)
    assert [row.canonical_id for row in tied.rows] == ["a", "z"]
    swapped_lists = [["B", "D", "A"], ["A", "B", "C"]]
    swapped = estimate_reciprocal_rank_fusion(_raw(ranked_lists=swapped_lists))
    original = estimate_reciprocal_rank_fusion(_raw())
    assert [row.canonical_id for row in swapped.rows] == [row.canonical_id for row in original.rows]
    assert all(_close(left.score, right.score) for left, right in zip(swapped.rows, original.rows, strict=True))
    assert _expected(swapped_lists, 60) == _expected(_LISTS, 60)
    assert [(item.list_index, item.rank) for item in swapped.rows[0].contributions] == [(0, 1), (1, 2)]
    disjoint = estimate_reciprocal_rank_fusion(_raw(ranked_lists=[["c"], ["a"], ["b"]], k=0))
    assert [row.canonical_id for row in disjoint.rows] == ["a", "b", "c"]
    assert all(row.score == 1.0 for row in disjoint.rows)
    outer = estimate_reciprocal_rank_fusion(_raw(ranked_lists=[], k=0))
    blanks = estimate_reciprocal_rank_fusion(_raw(ranked_lists=[[], []], k=60))
    assert outer.rows == () and blanks.rows == ()
    assert (outer.list_count, outer.placement_count, outer.unique_id_count) == (0, 0, 0)
    assert (blanks.list_count, blanks.placement_count, blanks.unique_id_count) == (2, 0, 0)


def test_bounds_admit_the_boundary_and_reject_before_fusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(fusion, "fuse_rankings", lambda *_args: calls.append(1))
    rejected = (
        _raw(ranked_lists=[["A", "A"]]),
        _raw(ranked_lists="AB"),
        _raw(ranked_lists=[["A", 1]]),
        _raw(ranked_lists=[[True]]),
        _raw(ranked_lists=[[""]]),
        _raw(k=-1),
        _raw(k=True),
        _raw(k=60.0),
        _raw(k="60"),
        _raw(k=65),
        _raw(ranked_lists=[[], [], [], [], []]),
        _raw(ranked_lists=[["a", "b", "c", "d", "e"]]),
        _raw(ranked_lists=[["a", "b", "c"], ["a", "b", "c"], ["a", "b", "c"]]),
        _raw(ranked_lists=[["a", "b", "c", "d"], ["e", "f", "g"]]),
        _raw(ranked_lists=[["abcdefghi"]]),
        _raw(ranked_lists=[["A", "B", "C", "D"], ["E", "F", "A", "B"]], k=49),
        _raw(ranked_lists=[["aaaa", "bbbb", "cccc", "dddd"]], k=0),
        {**_raw(), "retry": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_reciprocal_rank_fusion(values)
    assert calls == []
    monkeypatch.undo()
    lists = estimate_reciprocal_rank_fusion(_raw(ranked_lists=[[], [], [], []], k=0))
    wide = estimate_reciprocal_rank_fusion(_raw(ranked_lists=[["abcdefgh"]], k=0))
    counted = estimate_reciprocal_rank_fusion(
        _raw(ranked_lists=[["a", "b"], ["a", "b"], ["a", "b"], ["a", "b"]], k=0)
    )
    damped = estimate_reciprocal_rank_fusion(_raw(ranked_lists=[["a"]], k=64))
    worked = estimate_reciprocal_rank_fusion(
        _raw(ranked_lists=[["A", "B", "C", "D"], ["E", "F", "A", "B"]], k=48)
    )
    assert lists.list_count == 4 and lists.placement_count == 0
    assert len(wide.rows[0].canonical_id) == 8
    assert counted.placement_count == 8 and counted.unique_id_count == 2
    assert damped.k == 64 and damped.unique_id_count == 1
    identifiers = {worked.rows[index].canonical_id for index in range(worked.unique_id_count)}
    operand = 8 * 48 + 20
    assert operand + len(identifiers) == 410
    assert len(identifiers) + worked.placement_count + sum(len(item) for item in identifiers) == 20
    assert estimate_reciprocal_rank_fusion(_raw()) == estimate_reciprocal_rank_fusion(_raw())
