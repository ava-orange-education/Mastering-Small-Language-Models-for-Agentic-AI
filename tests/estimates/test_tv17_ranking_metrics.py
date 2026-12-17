"""Independent fixtures for synthetic Precision, Recall, and MRR at k."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import retrieval_ranking_metrics as ranking
from utm_lab.estimates.retrieval_ranking_metrics import estimate_ranking_metrics


def _query(query_id: object, retrieved: object, relevant: object) -> dict[str, object]:
    return {"query_id": query_id, "retrieved_ids": retrieved, "relevant_ids": relevant}


def _request(cutoff: object, queries: tuple[dict[str, object], ...]) -> dict[str, object]:
    return {"k": cutoff, "queries": list(queries)}


def test_reference_metrics_keep_query_order_and_the_cutoff() -> None:
    chosen = estimate_ranking_metrics(
        _request(
            5,
            (
                _query("q1", ["x", "a", "a", "b", "y", "c"], ["a", "b", "c", "d"]),
                _query("q2", ["z", "z"], ["z"]),
                _query("q3", ["x", "y", "w", "v", "u", "a"], ["a"]),
                _query("q4", ["p"], []),
            ),
        )
    )
    assert chosen.query_ids == ("q1", "q2", "q3", "q4")
    assert chosen.cutoff == 5
    assert chosen.query_count == 4
    assert chosen.retained[0] == ("x", "a", "b", "y", "c")
    assert chosen.hits == (3, 1, 0, 0)
    assert chosen.relevant_counts == (4, 1, 1, 0)
    assert chosen.precision == (0.6, 0.2, 0.0, 0.0)
    assert all(type(value) is float for value in chosen.precision)
    assert chosen.recall == (0.75, 1.0, 0.0, None)
    assert chosen.ranks == (2, 1, None, None)
    assert chosen.reciprocal_rank == (0.5, 1.0, 0.0, 0.0)
    assert chosen.mean_reciprocal_rank == 3 / 8
    assert type(chosen.reciprocal_rank[2]) is float
    deduped = estimate_ranking_metrics(_request(2, (_query("q", ["x", "x", "a"], ["a"]),)))
    assert deduped.retained == (("x", "a"),)
    assert deduped.hits == (1,)
    assert deduped.ranks == (2,)
    assert deduped.precision == (0.5,)
    empty = estimate_ranking_metrics(_request(5, (_query("q", [], ["a"]),)))
    assert empty.hits == (0,)
    assert empty.precision == (0.0,)
    assert empty.recall == (0.0,)
    assert empty.ranks == (None,)
    assert empty.reciprocal_rank == (0.0,)


def test_invalid_rankings_fail_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    wide = [f"i{index}" for index in range(16)]
    admitted = (
        _request(1, (_query("q", ["a"], ["a"]),)),
        _request(8, (_query("q", wide, []),)),
        _request(8, tuple(_query(f"q{index}", [], []) for index in range(8))),
        _request(1, (_query("a" * 16, ["b" * 16], []),)),
    )
    for values in admitted:
        estimate_ranking_metrics(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("ranking metrics ran")

    monkeypatch.setattr(ranking, "evaluate_ranking_metrics", _blocked)
    rejected = (
        _request(0, (_query("q", ["a"], ["a"]),)),
        _request(9, (_query("q", ["a"], ["a"]),)),
        _request(True, (_query("q", ["a"], ["a"]),)),
        _request(5, ()),
        _request(5, tuple(_query(f"q{index}", [], []) for index in range(9))),
        _request(5, (_query("q", ["a"], ["a", "a"]),)),
        _request(5, (_query("q", ["a"], []), _query("q", ["b"], []))),
        _request(5, (_query("q", ["a"] * 17, []),)),
        _request(1, (_query("q", ["a", "a.b"], ["a"]),)),
        {**_request(5, (_query("q", ["a"], []),)), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_ranking_metrics(values)
    assert calls == []
