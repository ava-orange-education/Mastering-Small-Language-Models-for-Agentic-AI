"""Independent tied-readout fixtures. Expected values are closed forms."""

import copy
import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import feature_superposition
from utm_lab.estimates.feature_superposition import estimate_feature_superposition

_D = [[1.0, 0.0, 3.0 / 5.0], [0.0, 1.0, -4.0 / 5.0]]
_G = (
    (1.0, 0.0, 3.0 / 5.0),
    (0.0, 1.0, -4.0 / 5.0),
    (3.0 / 5.0, -4.0 / 5.0, 1.0),
)


def _close(actual: float, expected: float) -> None:
    assert abs(actual - expected) <= 1e-12 + 1e-12 * abs(expected)


def _matvec(matrix: tuple[tuple[float, ...], ...], vector: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(
        sum(row[index] * vector[index] for index in range(len(vector)))
        for row in matrix
    )


def _request(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {"dictionary": _D, "activities": [[1.0, 0.0, 0.0]]}
    values.update(overrides)
    return values


def test_tv03_superposition_matches_the_independent_fixtures() -> None:
    dictionary = copy.deepcopy(_D)
    estimate = estimate_feature_superposition(
        {"dictionary": dictionary, "activities": [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]}
    )
    assert dictionary == _D
    assert estimate.dimension == 2 and estimate.feature_count == 3 and estimate.case_count == 2
    for actual, expected in zip(estimate.gram, _G, strict=True):
        for left, right in zip(actual, expected, strict=True):
            _close(left, right)
    _close(estimate.reconstructions[0][0], 1.0)
    _close(estimate.reconstructions[0][1], 0.0)
    for actual, expected in zip(estimate.readouts[0], (1.0, 0.0, 3.0 / 5.0), strict=True):
        _close(actual, expected)
    for actual, expected in zip(estimate.signed_errors[0], (0.0, 0.0, 3.0 / 5.0), strict=True):
        _close(actual, expected)
    _close(estimate.mse[0], 3.0 / 25.0)
    for actual, expected in zip(estimate.reconstructions[1], (8.0 / 5.0, 1.0 / 5.0), strict=True):
        _close(actual, expected)
    for actual, expected in zip(estimate.readouts[1], (8.0 / 5.0, 1.0 / 5.0, 4.0 / 5.0), strict=True):
        _close(actual, expected)
    for actual, expected in zip(estimate.signed_errors[1], (3.0 / 5.0, -4.0 / 5.0, -1.0 / 5.0), strict=True):
        _close(actual, expected)
    _close(estimate.mse[1], 26.0 / 75.0)
    for activity, readout in zip(estimate.activities, estimate.readouts, strict=True):
        for actual, expected in zip(readout, _matvec(estimate.gram, activity), strict=True):
            _close(actual, expected)


def test_tv03_identity_dictionary_has_zero_signed_error() -> None:
    estimate = estimate_feature_superposition(
        {"dictionary": [[1.0, 0.0], [0.0, 1.0]], "activities": [[1.0, -2.0]]}
    )
    for actual in (*estimate.signed_errors[0], estimate.mse[0]):
        _close(actual, 0.0)
    for actual, expected in zip(estimate.readouts[0], (1.0, -2.0), strict=True):
        _close(actual, expected)


def test_tv03_overcomplete_null_vector_reconstructs_to_zero() -> None:
    activity = (-3.0, 4.0, 5.0)
    assert any(value != 0.0 for value in activity)
    estimate = estimate_feature_superposition(
        {"dictionary": _D, "activities": [list(activity)]}
    )
    for actual in estimate.reconstructions[0]:
        _close(actual, 0.0)
    for actual, expected in zip(estimate.readouts[0], _matvec(estimate.gram, activity), strict=True):
        _close(actual, expected)


def test_tv03_invalid_columns_and_shapes_are_rejected_before_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluations = {"count": 0}
    norms = {"count": 0}
    original_evaluate = feature_superposition._evaluate
    original_norms = feature_superposition._column_norms

    def _counted_evaluate(*args: object) -> object:
        evaluations["count"] += 1
        return original_evaluate(*args)  # type: ignore[arg-type]

    def _counted_norms(dictionary: object) -> object:
        norms["count"] += 1
        return original_norms(dictionary)  # type: ignore[arg-type]

    monkeypatch.setattr(feature_superposition, "_evaluate", _counted_evaluate)
    monkeypatch.setattr(feature_superposition, "_column_norms", _counted_norms)
    rejected = (
        {"dictionary": [[1.0, 0.0], [0.0]], "activities": [[1.0, 0.0]]},
        {"dictionary": _D, "activities": [[1.0, 0.0]]},
        {"dictionary": [[True, False], [False, True]], "activities": [[1.0, 0.0]]},
        {"dictionary": [["1", "0"], ["0", "1"]], "activities": [[1.0, 0.0]]},
        {"dictionary": None, "activities": [[1.0]]},
        {"dictionary": [[1.0]], "activities": None},
        {"dictionary": [[math.inf]], "activities": [[1.0]]},
        {"dictionary": [[1.0]], "activities": [[math.nan]]},
        {"dictionary": [], "activities": [[1.0]]},
        {"dictionary": [[1.0]], "activities": []},
    )
    for values in rejected:
        with pytest.raises(ContractViolation) as caught:
            estimate_feature_superposition(values)
        assert caught.value.code == "INVALID_PARAMETER"
    assert evaluations["count"] == 0
    assert norms["count"] == 0
    with pytest.raises(ContractViolation, match="zero column") as zero:
        estimate_feature_superposition(
            {"dictionary": [[1.0, 0.0], [0.0, 0.0]], "activities": [[0.0, 1.0]]}
        )
    assert zero.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="not unit length") as tilted:
        estimate_feature_superposition(
            {"dictionary": [[1.0, 0.5], [0.0, 0.5]], "activities": [[1.0, 0.0]]}
        )
    assert tilted.value.code == "INVALID_PARAMETER"
    assert evaluations["count"] == 0
    assert norms["count"] == 2


def test_tv03_declared_bounds_admit_inclusive_shapes_and_reject_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluations = {"count": 0}
    norms = {"count": 0}
    original_evaluate = feature_superposition._evaluate
    original_norms = feature_superposition._column_norms

    def _counted_evaluate(*args: object) -> object:
        evaluations["count"] += 1
        return original_evaluate(*args)  # type: ignore[arg-type]

    def _counted_norms(dictionary: object) -> object:
        norms["count"] += 1
        return original_norms(dictionary)  # type: ignore[arg-type]

    monkeypatch.setattr(feature_superposition, "_evaluate", _counted_evaluate)
    monkeypatch.setattr(feature_superposition, "_column_norms", _counted_norms)
    wide = estimate_feature_superposition(
        {
            "dictionary": [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            "activities": [[1.0, 0.0, 0.0, 0.0]],
        }
    )
    deep = estimate_feature_superposition(
        {
            "dictionary": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
            "activities": [[1.0, -1.0], [0.0, 1.0]],
        }
    )
    repeated = estimate_feature_superposition(
        {"dictionary": [[1.0]], "activities": [[0.5], [-0.5], [0.25], [-0.25]]}
    )
    magnitude = estimate_feature_superposition(
        {"dictionary": [[1.0]], "activities": [[1000.0]]}
    )
    assert wide.feature_count == 4 and deep.dimension == 4
    assert repeated.case_count == 4
    assert magnitude.activities[0][0] == 1000.0 and magnitude.mse[0] == 0.0
    assert evaluations["count"] == 4 and norms["count"] == 4
    evaluations["count"] = 0
    norms["count"] = 0
    cases = (
        (
            {
                "dictionary": [[1.0, 0.0, 0.0, 0.0, 0.0]],
                "activities": [[1.0, 0.0, 0.0, 0.0, 0.0]],
            },
            "feature count exceeds",
        ),
        (
            {
                "dictionary": [[1.0], [0.0], [0.0], [0.0], [0.0]],
                "activities": [[1.0]],
            },
            "dimension exceeds",
        ),
        (
            {"dictionary": [[1.0]], "activities": [[1.0]] * 5},
            "case count exceeds",
        ),
        (
            {
                "dictionary": [[1.0, 0.0, 0.0, 0.0]] * 4,
                "activities": [[1.0, 0.0, 0.0, 0.0]],
            },
            "element bound",
        ),
        (
            {
                "dictionary": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                "activities": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            },
            "superposition work",
        ),
        (
            {"dictionary": [[1.0, 0.0, 0.0]], "activities": [[1.0, 0.0, 0.0]] * 4},
            "superposition output",
        ),
        ({"dictionary": [[1001.0]], "activities": [[1.0]]}, "magnitude"),
        ({"dictionary": [[1.0]], "activities": [[-1001.0]]}, "magnitude"),
    )
    for values, message in cases:
        with pytest.raises(ContractViolation, match=message) as caught:
            estimate_feature_superposition(values)
        assert caught.value.code == "INVALID_PARAMETER"
    assert evaluations["count"] == 0
    assert norms["count"] == 0
