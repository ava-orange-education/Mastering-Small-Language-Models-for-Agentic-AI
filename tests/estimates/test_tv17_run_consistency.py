"""Independent fixtures for repeated-run consistency."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import repeated_run_consistency as consistency
from utm_lab.estimates.repeated_run_consistency import estimate_run_consistency

_PAIRS = (
    ("c", "a", 8000),
    ("c", "b", 7000),
    ("b", "a", 9000),
)


def test_canonical_mean_and_the_endpoint_scores() -> None:
    chosen = estimate_run_consistency(_request("t1", ("a", "b", "c"), _PAIRS))
    assert chosen.run_ids == ("a", "b", "c")
    assert chosen.canonical == (("a", "b", 9000), ("a", "c", 8000), ("b", "c", 7000))
    assert chosen.numerator == 24000
    assert chosen.denominator == 30000
    assert chosen.consistency == 0.8
    assert type(chosen.consistency) is float
    assert chosen.evidence == "t1|3|3|24000|30000|0.8|a,b:9000;a,c:8000;b,c:7000"
    permuted = estimate_run_consistency(
        _request("t1", ("a", "b", "c"), (("b", "a", 9000), ("a", "c", 8000), ("b", "c", 7000)))
    )
    assert permuted.canonical == chosen.canonical
    assert permuted.consistency == chosen.consistency
    low = estimate_run_consistency(_request("t1", ("a", "b"), (("b", "a", 0),)))
    high = estimate_run_consistency(_request("t1", ("a", "b"), (("a", "b", 10000),)))
    assert low.consistency == 0.0
    assert type(low.consistency) is float
    assert "insufficient_runs" not in low.evidence
    assert high.consistency == 1.0
    none = estimate_run_consistency(_request("t1", (), ()))
    one = estimate_run_consistency(_request("t1", ("a",), ()))
    assert none.consistency is None
    assert one.consistency is None
    assert none.numerator == one.numerator == 0
    assert none.denominator == one.denominator == 0
    assert "insufficient_runs" in none.evidence
    runs = tuple(f"r{index}" for index in range(8))
    full = tuple(
        (runs[later], runs[earlier], 10000)
        for earlier in range(8)
        for later in range(earlier + 1, 8)
    )
    wide = estimate_run_consistency(_request("t1", runs, full))
    assert wide.run_count == 8
    assert wide.pair_count == 28
    assert wide.consistency == 1.0


def test_invalid_groups_fail_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    for values in (
        _request("t1", ("a", "b", "c"), _PAIRS),
        _request("t1", (), ()),
        _request("a" * 16, ("b" * 16, "c"), ((("c", "b" * 16, 0),))),
    ):
        estimate_run_consistency(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("run consistency ran")

    monkeypatch.setattr(consistency, "evaluate_run_consistency", _blocked)
    rejected = (
        _request("t1", ("a", "b", "c"), _PAIRS[:2]),
        _request("t1", ("a", "b"), (("a", "b", 1), ("b", "a", 1))),
        _request("t1", ("a", "b"), (("a", "z", 1),)),
        _request("t1", ("a", "b"), (("a", "a", 1),)),
        _request("t1", ("a",), (("a", "a", 1),)),
        _request("t1", tuple(f"r{index}" for index in range(9)), ()),
        _request("t1", ("a", "a"), ()),
        _request("t1", ("a.b",), ()),
        _request("t1", ("a", "b"), (("a", "b", True),)),
        _request("t1", ("a", "b", "c"), (_PAIRS[0], _PAIRS[1], ("a", "b", 10001))),
        {**_request("t1", ("a", "b"), (("a", "b", 1),)), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_run_consistency(values)
    assert calls == []


def _request(
    task_id: object,
    runs: tuple[object, ...],
    pairs: tuple[tuple[object, object, object], ...],
) -> dict[str, object]:
    return {
        "task_id": task_id,
        "run_ids": list(runs),
        "pairs": [
            {"run_a_id": left, "run_b_id": right, "similarity_bps": similarity}
            for left, right, similarity in pairs
        ],
    }
