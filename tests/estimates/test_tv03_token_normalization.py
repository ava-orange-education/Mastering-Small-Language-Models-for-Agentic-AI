"""Independent LayerNorm and RMSNorm fixtures. Expected values are not estimator calls."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import normalization
from utm_lab.estimates.token_normalization import estimate_token_normalization

_RELATIVE = 1e-12
_ABSOLUTE = 1e-12


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE)


def _population_variance(row: tuple[float, ...]) -> float:
    mean = sum(row) / len(row)
    return sum((value - mean) ** 2 for value in row) / len(row)


def _filled(rows: int, cols: int, value: float = 1.0) -> list[list[float]]:
    return [[value] * cols for _row in range(rows)]


def _layer(rows: list[list[float]], epsilon: float = 3, **overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "variant": "layer_norm",
        "x": rows,
        "gamma": [1.0] * len(rows[0]),
        "beta": [0.0] * len(rows[0]),
        "epsilon": epsilon,
    }
    values.update(overrides)
    return values


def test_tv03_layer_norm_matches_the_independent_row() -> None:
    estimate = estimate_token_normalization(
        _layer([[1, 3]], gamma=[2, 3], beta=[1, -1], epsilon=3)
    )
    assert estimate.token_count == 1 and estimate.model_dimension == 2
    assert estimate.means == (2.0,)
    assert estimate.variances == (1.0,)
    assert estimate.denominators == (2.0,)
    assert estimate.output == ((0.0, 0.5),)


def test_tv03_rms_norm_matches_the_independent_row() -> None:
    estimate = estimate_token_normalization(
        {"variant": "rms_norm", "x": [[1, 3]], "gamma": [2, 3], "epsilon": 4}
    )
    assert estimate.mean_squares == (5.0,)
    assert estimate.denominators == (3.0,)
    _close(estimate.output[0][0], 2 / 3)
    assert estimate.output[0][1] == 3.0


def test_tv03_constant_and_zero_rows_follow_the_epsilon_formulas() -> None:
    constant = estimate_token_normalization(_layer([[4, 4]], gamma=[2, 3], beta=[1, -1], epsilon=3))
    assert constant.variances == (0.0,)
    _close(constant.denominators[0], math.sqrt(3))
    assert constant.output == ((1.0, -1.0),)
    singleton = estimate_token_normalization(_layer([[5]], gamma=[2], beta=[7], epsilon=3))
    assert singleton.variances == (0.0,)
    assert singleton.output == ((7.0,),)
    zero = estimate_token_normalization(
        {"variant": "rms_norm", "x": [[0, 0]], "gamma": [2, 3], "epsilon": 4}
    )
    assert zero.mean_squares == (0.0,)
    assert zero.denominators == (2.0,)
    assert zero.output == ((0.0, 0.0),)


def test_tv03_pre_affine_layer_norm_variance_matches_the_identity() -> None:
    estimate = estimate_token_normalization(_layer([[1, 3]], gamma=[1, 1], beta=[0, 0], epsilon=3))
    assert estimate.variances == (1.0,)
    _close(_population_variance(estimate.output[0]), 0.25)
    _close(_population_variance(estimate.output[0]), 1 / (1 + 3))


def test_tv03_each_row_is_independent_of_the_other_rows() -> None:
    layer_gamma = {"gamma": [2, 3], "beta": [1, -1], "epsilon": 3}
    original = estimate_token_normalization(_layer([[1, 3], [4, 6]], **layer_gamma))
    changed = estimate_token_normalization(_layer([[9, -2], [4, 6]], **layer_gamma))
    alone = estimate_token_normalization(_layer([[4, 6]], **layer_gamma))
    assert changed.output[1] == original.output[1] == alone.output[0]
    assert changed.means[1] == original.means[1] == alone.means[0]
    assert changed.variances[1] == original.variances[1] == alone.variances[0]
    assert changed.denominators[1] == original.denominators[1] == alone.denominators[0]
    rms = {"variant": "rms_norm", "gamma": [2, 3], "epsilon": 4}
    original_rms = estimate_token_normalization({**rms, "x": [[1, 3], [0, 0]]})
    changed_rms = estimate_token_normalization({**rms, "x": [[8, 1], [0, 0]]})
    alone_rms = estimate_token_normalization({**rms, "x": [[0, 0]]})
    assert changed_rms.output[1] == original_rms.output[1] == alone_rms.output[0]
    assert changed_rms.mean_squares[1] == original_rms.mean_squares[1] == alone_rms.mean_squares[0]
    assert changed_rms.denominators[1] == original_rms.denominators[1] == alone_rms.denominators[0]


def test_tv03_normalization_accepts_declared_boundaries_and_rejects_the_next_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}
    original_layer = normalization.layer_norm_row
    original_rms = normalization.rms_norm_row

    def _counted_layer(*args: object, **kwargs: object) -> object:
        calls["count"] += 1
        return original_layer(*args, **kwargs)

    def _counted_rms(*args: object, **kwargs: object) -> object:
        calls["count"] += 1
        return original_rms(*args, **kwargs)

    monkeypatch.setattr(normalization, "layer_norm_row", _counted_layer)
    monkeypatch.setattr(normalization, "rms_norm_row", _counted_rms)
    assert 4 * 4 * 4 + 2 * 4 == 72
    assert 1 * 8 + 2 * 8 == 24
    assert 8 * 1 + 3 * 8 == 32
    accepted_work = estimate_token_normalization(_layer(_filled(4, 4), epsilon=1))
    accepted_width = estimate_token_normalization(_layer(_filled(1, 8), epsilon=1))
    accepted_output = estimate_token_normalization(_layer(_filled(8, 1), epsilon=1))
    assert (accepted_work.token_count, accepted_width.model_dimension, accepted_output.token_count) == (4, 8, 8)
    assert calls["count"] == 4 + 1 + 8
    estimate_token_normalization(_layer([[1, 3]], epsilon=1e-6))
    estimate_token_normalization(_layer([[1_000_000, 0]], gamma=[1_000_000, 1], beta=[0, 0], epsilon=1_000_000))
    calls["count"] = 0
    with pytest.raises(ContractViolation, match="element bound") as inputs:
        estimate_token_normalization(_layer(_filled(2, 8), epsilon=1))
    assert inputs.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="normalization work") as work:
        estimate_token_normalization(_layer(_filled(8, 2), epsilon=1))
    assert work.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="normalization output") as output:
        estimate_token_normalization(_layer(_filled(7, 2), epsilon=1))
    assert output.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="row count") as rows:
        estimate_token_normalization(_layer(_filled(9, 1), epsilon=1))
    assert rows.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="width exceeds") as width:
        estimate_token_normalization(_layer(_filled(1, 9), epsilon=1))
    assert width.value.code == "INVALID_PARAMETER"
    assert calls["count"] == 0


@pytest.mark.parametrize(
    "values",
    [
        {"variant": "rms_norm", "x": [[1, 3]], "gamma": [2, 3], "beta": [0, 0], "epsilon": 4},
        {"variant": "rms_norm", "x": [[1, 3]], "gamma": [2, 3], "beta": None, "epsilon": 4},
        {"variant": "layer_norm", "x": [[1, 3]], "gamma": [2, 3], "epsilon": 3},
        {"variant": "batch_norm", "x": [[1, 3]], "gamma": [1, 1], "beta": [0, 0], "epsilon": 3},
        {"variant": "layer_norm", "x": [], "gamma": [1], "beta": [0], "epsilon": 3},
        {"variant": "layer_norm", "x": [[1, 3], [0]], "gamma": [1, 1], "beta": [0, 0], "epsilon": 3},
        {"variant": "layer_norm", "x": [[1, 3]], "gamma": [1], "beta": [0, 0], "epsilon": 3},
        {"variant": "layer_norm", "x": [[1, 3]], "gamma": [1, 1], "beta": [0], "epsilon": 3},
        {"variant": "layer_norm", "x": [[True, False]], "gamma": [1, 1], "beta": [0, 0], "epsilon": 3},
        {"variant": "layer_norm", "x": [["1", "3"]], "gamma": [1, 1], "beta": [0, 0], "epsilon": 3},
        {"variant": "layer_norm", "x": None, "gamma": [1, 1], "beta": [0, 0], "epsilon": 3},
        {"variant": "layer_norm", "x": [[float("nan"), 1]], "gamma": [1, 1], "beta": [0, 0], "epsilon": 3},
        {"variant": "layer_norm", "x": [[1, 3]], "gamma": [1, 1], "beta": [0, 0], "epsilon": 0},
        {"variant": "layer_norm", "x": [[1, 3]], "gamma": [1, 1], "beta": [0, 0], "epsilon": -1},
        {"variant": "rms_norm", "x": [[1, 3]], "gamma": [1, 1], "epsilon": 1_000_001},
        {"variant": "layer_norm", "x": [[1, 3]], "gamma": [1, 1], "beta": [0, 0], "epsilon": None},
        {"variant": "layer_norm", "x": [[1_000_001, 0]], "gamma": [1, 1], "beta": [0, 0], "epsilon": 3},
    ],
)
def test_tv03_normalization_rejects_invalid_inputs(values: dict[str, object]) -> None:
    with pytest.raises(ContractViolation) as caught:
        estimate_token_normalization(values)
    assert caught.value.code == "INVALID_PARAMETER"
