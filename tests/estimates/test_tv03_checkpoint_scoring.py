"""Independent checkpoint scores. Expected counts are integer closed forms."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import checkpoint_scoring
from utm_lab.estimates.checkpoint_scoring import estimate_checkpoint_scoring

_STEPS = [0, 10, 30, 60]
_COUNTS = [[1, 1], [2, 2], [3, 3], [4, 4]]


def _close(actual: float, expected: float) -> None:
    assert abs(actual - expected) <= 1e-12 + 1e-12 * abs(expected)


def test_tv03_checkpoint_scores_match_the_independent_fixture() -> None:
    estimate = estimate_checkpoint_scoring(
        {"steps": _STEPS, "substeps": 4, "correct_substeps": _COUNTS}
    )
    assert estimate.partial_numerators == (2, 4, 6, 8)
    assert estimate.partial_denominator == 8
    assert estimate.all_numerators == (0, 0, 0, 2)
    assert estimate.all_denominator == 2
    for actual, expected in zip(estimate.partial_fractions, (0.25, 0.5, 0.75, 1.0), strict=True):
        _close(actual, expected)
    for actual, expected in zip(estimate.all_fractions, (0.0, 0.0, 0.0, 1.0), strict=True):
        _close(actual, expected)
    assert [(item.start_step, item.end_step) for item in estimate.intervals] == [
        (0, 10),
        (10, 30),
        (30, 60),
    ]
    for actual, expected in zip(
        (item.partial_change for item in estimate.intervals),
        (0.25, 0.25, 0.25),
        strict=True,
    ):
        _close(actual, expected)
    for actual, expected in zip(
        (item.all_correct_change for item in estimate.intervals),
        (0.0, 0.0, 1.0),
        strict=True,
    ):
        _close(actual, expected)


def test_tv03_equal_partial_credit_can_hide_the_exact_match_rule() -> None:
    estimate = estimate_checkpoint_scoring(
        {"steps": [0, 10], "substeps": 4, "correct_substeps": [[4, 0], [2, 2]]}
    )
    _close(estimate.partial_fractions[0], 0.5)
    _close(estimate.partial_fractions[1], 0.5)
    _close(estimate.all_fractions[0], 0.5)
    _close(estimate.all_fractions[1], 0.0)
    _close(estimate.intervals[0].partial_change, 0.0)
    _close(estimate.intervals[0].all_correct_change, -0.5)


def test_tv03_nonmonotone_counts_keep_signed_changes() -> None:
    estimate = estimate_checkpoint_scoring(
        {
            "steps": [0, 10, 30, 60],
            "substeps": 4,
            "correct_substeps": [[4, 0], [2, 2], [0, 0], [4, 4]],
        }
    )
    partial = [item.partial_change for item in estimate.intervals]
    exact = [item.all_correct_change for item in estimate.intervals]
    for actual, expected in zip(partial, (0.0, -0.5, 1.0), strict=True):
        _close(actual, expected)
    for actual, expected in zip(exact, (-0.5, 0.0, 1.0), strict=True):
        _close(actual, expected)
    assert partial[1] < 0.0 and exact[0] < 0.0


def test_tv03_invalid_scores_are_rejected_before_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}
    original = checkpoint_scoring._score

    def _counted(*args: object) -> object:
        calls["count"] += 1
        return original(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(checkpoint_scoring, "_score", _counted)
    rejected = (
        {"steps": [0, 0], "substeps": 4, "correct_substeps": [[1, 1], [2, 2]]},
        {"steps": [10, 0], "substeps": 4, "correct_substeps": [[1, 1], [2, 2]]},
        {"steps": [0], "substeps": 4, "correct_substeps": [[1, 1]]},
        {"steps": _STEPS, "substeps": 4, "correct_substeps": [[1, 1], [2], [3, 3], [4, 4]]},
        {"steps": [0, 10], "substeps": 4, "correct_substeps": [[1, 1]]},
        {"steps": [0, 10], "substeps": 4, "correct_substeps": [[5, 0], [1, 1]]},
        {"steps": [0, 10], "substeps": 4, "correct_substeps": [[-1, 0], [1, 1]]},
        {"steps": [True, 10], "substeps": 4, "correct_substeps": [[1, 1], [2, 2]]},
        {"steps": [0.0, 10], "substeps": 4, "correct_substeps": [[1, 1], [2, 2]]},
        {"steps": ["0", "10"], "substeps": 4, "correct_substeps": [[1, 1], [2, 2]]},
        {"steps": _STEPS, "substeps": True, "correct_substeps": _COUNTS},
        {"steps": _STEPS, "substeps": 4, "correct_substeps": [[1, True], [2, 2], [3, 3], [4, 4]]},
        {"steps": None, "substeps": 4, "correct_substeps": _COUNTS},
        {"steps": _STEPS, "substeps": None, "correct_substeps": _COUNTS},
    )
    for values in rejected:
        with pytest.raises(ContractViolation) as caught:
            estimate_checkpoint_scoring(values)
        assert caught.value.code == "INVALID_PARAMETER"
    assert calls["count"] == 0


def test_tv03_declared_scoring_bounds_admit_one_boundary_and_reject_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}
    original = checkpoint_scoring._score

    def _counted(*args: object) -> object:
        calls["count"] += 1
        return original(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(checkpoint_scoring, "_score", _counted)
    boundary = estimate_checkpoint_scoring(
        {"steps": [0, 64], "substeps": 8, "correct_substeps": [[0], [8]]}
    )
    checkpoints = estimate_checkpoint_scoring(
        {"steps": [0, 1, 2, 3], "substeps": 1, "correct_substeps": [[0], [1], [0], [1]]}
    )
    items = estimate_checkpoint_scoring(
        {"steps": [0, 1], "substeps": 1, "correct_substeps": [[0, 0, 0, 0], [1, 1, 1, 1]]}
    )
    assert boundary.steps[-1] == 64 and boundary.substeps == 8
    assert checkpoints.steps == (0, 1, 2, 3)
    assert items.all_denominator == 4
    assert calls["count"] == 3
    calls["count"] = 0
    cases = (
        ({"steps": [0, 1, 2, 3, 4], "substeps": 1, "correct_substeps": [[0]] * 5}, "checkpoint count"),
        ({"steps": [0, 1], "substeps": 1, "correct_substeps": [[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]]}, "item count"),
        ({"steps": [0, 65], "substeps": 1, "correct_substeps": [[0], [1]]}, "step exceeds"),
        ({"steps": [0, 1], "substeps": 9, "correct_substeps": [[0], [9]]}, "substeps exceed"),
        (
            {"steps": [0, 1, 2, 3], "substeps": 1, "correct_substeps": [[0, 0, 0, 0]] * 4},
            "checkpoint scoring work",
        ),
        (
            {"steps": [0, 1, 2, 3], "substeps": 1, "correct_substeps": [[0, 0, 0]] * 4},
            "serialized checkpoint scoring",
        ),
    )
    for values, message in cases:
        with pytest.raises(ContractViolation, match=message) as caught:
            estimate_checkpoint_scoring(values)
        assert caught.value.code == "INVALID_PARAMETER"
    assert calls["count"] == 0
