"""Independent fixtures for weighted episode success."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import weighted_episode_success as episodes
from utm_lab.estimates.weighted_episode_success import estimate_episode_success


def test_rubric_rates_stay_independent_of_compliance() -> None:
    chosen = estimate_episode_success({"episodes": _batch(True)})
    assert chosen.total == 40
    assert (chosen.full_count, chosen.partial_count, chosen.failed_count) == (28, 6, 6)
    assert chosen.weighted_numerator == 62
    assert chosen.weighted_denominator == 80
    assert chosen.weighted_success == 0.775
    assert chosen.weighted_success == 31 / 40
    assert chosen.full_success_rate == 0.7
    assert chosen.violation_ids == ()
    assert (chosen.compliant_full_count, chosen.compliant_partial_count) == (28, 6)
    assert chosen.evidence == "40|28|6|6|62|80|0.775|0.7|0||28|6"
    flipped = estimate_episode_success({"episodes": _batch(False)})
    assert flipped.weighted_success == chosen.weighted_success
    assert flipped.full_success_rate == chosen.full_success_rate
    assert flipped.violation_ids == ("f01", "p01", "d01")
    assert (flipped.compliant_full_count, flipped.compliant_partial_count) == (27, 5)
    assert flipped.evidence.endswith("|3|f01,p01,d01|27|5")
    empty = estimate_episode_success({"episodes": []})
    failed = estimate_episode_success({"episodes": _rows(("d01", "d02"), "failed", True)})
    full = estimate_episode_success({"episodes": _rows(("f01", "f02"), "full", True)})
    partial = estimate_episode_success({"episodes": _rows(("p01",), "partial", True)})
    assert empty.weighted_numerator == empty.weighted_denominator == 0
    assert empty.weighted_success is None
    assert empty.full_success_rate is None
    assert empty.evidence == "0|0|0|0|0|0|zero_episodes|zero_episodes|0||0|0"
    assert failed.weighted_success == 0.0
    assert type(failed.weighted_success) is float
    assert type(failed.full_success_rate) is float
    assert "zero_episodes" not in failed.evidence
    assert full.weighted_success == 1.0
    assert full.full_success_rate == 1.0
    assert partial.weighted_numerator == 1
    assert partial.weighted_denominator == 2
    assert partial.weighted_success == 0.5
    assert partial.full_success_rate == 0.0
    wide = estimate_episode_success(
        {"episodes": _rows(tuple(f"e{index:02d}" for index in range(64)), "full", True)}
    )
    assert wide.total == 64
    assert wide.weighted_success == 1.0
    long_id = estimate_episode_success(
        {"episodes": _rows(("a" * 16,), "partial", False)}
    )
    assert long_id.violation_ids == ("a" * 16,)
    assert long_id.compliant_partial_count == 0


def test_invalid_batches_fail_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    for values in (
        {"episodes": _batch(True)},
        {"episodes": []},
        {"episodes": _rows(("a" * 16,), "failed", True)},
    ):
        estimate_episode_success(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("episode success ran")

    monkeypatch.setattr(episodes, "evaluate_episode_success", _blocked)
    malformed = _rows(("f01",), "full", False)
    malformed.append({"episode_id": "f02", "outcome": "done", "compliant": True})
    rejected = (
        {"episodes": malformed},
        {"episodes": _rows(("f01", "f01"), "full", True)},
        {"episodes": _rows(("a.b",), "full", True)},
        {"episodes": [{"episode_id": "f01", "outcome": "full", "compliant": "true"}]},
        {"episodes": [{"episode_id": "f01", "outcome": "full", "compliant": True, "note": 1}]},
        {"episodes": _rows(tuple(f"e{index:02d}" for index in range(65)), "failed", True)},
        {"episodes": [], "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_episode_success(values)
    assert calls == []


def _batch(compliant: bool) -> list[dict[str, object]]:
    rows = _rows(tuple(f"f{index:02d}" for index in range(1, 29)), "full", True)
    rows.extend(_rows(tuple(f"p{index:02d}" for index in range(1, 7)), "partial", True))
    rows.extend(_rows(tuple(f"d{index:02d}" for index in range(1, 7)), "failed", True))
    if not compliant:
        for episode_id in ("f01", "p01", "d01"):
            row = next(item for item in rows if item["episode_id"] == episode_id)
            row["compliant"] = False
    return rows


def _rows(ids: tuple[str, ...], outcome: str, compliant: bool) -> list[dict[str, object]]:
    return [
        {"episode_id": episode_id, "outcome": outcome, "compliant": compliant}
        for episode_id in ids
    ]
