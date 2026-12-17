"""Independent position-wise ReLU fixtures. Expected values are not estimator calls."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import relu_ffn
from utm_lab.estimates.position_wise_ffn import estimate_position_wise_ffn

_X = [[1, 2], [-2, -1]]
_W1 = [[1, -2, 0], [2, 1, -1]]
_B1 = [-1, 1, 1]
_W2 = [[2, -1], [-1, 3], [4, 2]]
_B2 = [1, -2]


def _request(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {"x": _X, "w1": _W1, "b1": _B1, "w2": _W2, "b2": _B2}
    values.update(overrides)
    return values


def _filled(rows: int, cols: int, value: float = 1.0) -> list[list[float]]:
    return [[value] * cols for _row in range(rows)]


def test_tv03_relu_ffn_matches_the_independent_fixture() -> None:
    estimate = estimate_position_wise_ffn(_request())
    assert estimate.token_count == 2
    assert estimate.model_dimension == 2
    assert estimate.hidden_dimension == 3
    assert len(estimate.preactivation) == 2 and len(estimate.preactivation[0]) == 3
    assert len(estimate.activation) == 2 and len(estimate.activation[0]) == 3
    assert len(estimate.output) == 2 and len(estimate.output[0]) == 2
    assert estimate.preactivation == ((4.0, 1.0, -1.0), (-5.0, 4.0, 2.0))
    assert estimate.activation == ((4.0, 1.0, 0.0), (0.0, 4.0, 2.0))
    assert estimate.output == ((8.0, -3.0), (5.0, 14.0))
    assert estimate.output[0][1] == -3.0


def test_tv03_zero_preactivation_and_row_independence() -> None:
    zero = estimate_position_wise_ffn(_request(x=[[0, 1]]))
    assert zero.preactivation == ((1.0, 2.0, 0.0),)
    assert zero.activation == ((1.0, 2.0, 0.0),)
    assert zero.output == ((1.0, 3.0),)
    original = estimate_position_wise_ffn(_request())
    changed = estimate_position_wise_ffn(_request(x=[[0, 1], [-2, -1]]))
    assert changed.preactivation[1] == original.preactivation[1] == (-5.0, 4.0, 2.0)
    assert changed.activation[1] == original.activation[1] == (0.0, 4.0, 2.0)
    assert changed.output[1] == original.output[1] == (5.0, 14.0)


def test_tv03_zero_output_projection_broadcasts_the_second_bias() -> None:
    estimate = estimate_position_wise_ffn(_request(w2=[[0, 0], [0, 0], [0, 0]]))
    assert estimate.output == ((1.0, -2.0), (1.0, -2.0))


def test_tv03_ffn_accepts_declared_boundaries_and_rejects_the_next_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}
    original = relu_ffn.position_wise_relu

    def _counted(*args: object, **kwargs: object) -> object:
        calls["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(relu_ffn, "position_wise_relu", _counted)
    assert 2 * 2 * 4 * 4 + 2 * (2 * 4 + 4) == 88
    assert 2 * 4 + 4 * 4 + 4 + 4 * 4 + 4 == 48
    assert 2 * 4 * 4 == 32
    assert 4 * (2 * 4 + 1) == 36
    accepted_work = estimate_position_wise_ffn(
        {
            "x": _filled(2, 4),
            "w1": _filled(4, 4),
            "b1": [1.0] * 4,
            "w2": _filled(4, 4),
            "b2": [1.0] * 4,
        }
    )
    accepted_output = estimate_position_wise_ffn(
        {
            "x": _filled(4, 1),
            "w1": _filled(1, 4),
            "b1": [1.0] * 4,
            "w2": _filled(4, 1),
            "b2": [1.0],
        }
    )
    assert accepted_work.hidden_dimension == 4
    assert accepted_output.token_count == 4
    assert calls["count"] == 2
    calls["count"] = 0
    with pytest.raises(ContractViolation, match="element bound") as inputs:
        estimate_position_wise_ffn(
            {
                "x": _filled(2, 8),
                "w1": _filled(8, 4),
                "b1": [1.0] * 4,
                "w2": _filled(4, 8),
                "b2": [1.0] * 8,
            }
        )
    assert inputs.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="feed-forward work") as work:
        estimate_position_wise_ffn(
            {
                "x": _filled(4, 2),
                "w1": _filled(2, 4),
                "b1": [1.0] * 4,
                "w2": _filled(4, 2),
                "b2": [1.0] * 2,
            }
        )
    assert work.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="feed-forward output") as output:
        estimate_position_wise_ffn(
            {
                "x": _filled(8, 1),
                "w1": _filled(1, 2),
                "b1": [1.0] * 2,
                "w2": _filled(2, 1),
                "b2": [1.0],
            }
        )
    assert output.value.code == "INVALID_PARAMETER"
    assert calls["count"] == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"x": []},
        {"x": [[1, 2], [0]]},
        {"x": [[True, False], [False, True]]},
        {"x": [["1", "2"], ["-2", "-1"]]},
        {"x": None},
        {"w1": [[float("nan"), 0, 0], [0, 0, 0]]},
        {"b1": [float("inf"), 1, 1]},
        {"w1": [[1, -2], [2, 1]]},
        {"b1": [-1, 1]},
        {"w2": [[2, -1], [-1, 3]]},
        {"b2": [1]},
        {"x": [[1_000_001, 0], [0, 1]]},
        {"x": _filled(9, 1), "w1": _filled(1, 1), "b1": [0.0], "w2": _filled(1, 1), "b2": [0.0]},
    ],
)
def test_tv03_ffn_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    with pytest.raises(ContractViolation) as caught:
        estimate_position_wise_ffn(_request(**overrides))
    assert caught.value.code == "INVALID_PARAMETER"
