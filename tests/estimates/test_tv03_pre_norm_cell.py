"""Independent pre-norm cell fixtures. Expected residuals are not estimator calls."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import causal_attention, normalization, relu_ffn, rope_geometry
from utm_lab.estimates.transformer_cell import estimate_pre_norm_cell

_IDENTITY = [[1, 0], [0, 1]]


def _reference(rope: bool) -> dict[str, object]:
    return {
        "x": [[1, -1], [-1, 1]],
        "ln1_gamma": [2, 2],
        "ln1_beta": [0, 0],
        "ln1_epsilon": 3,
        "ln2_gamma": [1, 1],
        "ln2_beta": [0, 0],
        "ln2_epsilon": 3,
        "w_q": _IDENTITY,
        "w_k": _IDENTITY,
        "w_v": _IDENTITY,
        "w_o": _IDENTITY,
        "w1": _IDENTITY,
        "b1": [0, 0],
        "w2": _IDENTITY,
        "b2": [0, 0],
        "rope": rope,
    }


def _filled(rows: int, cols: int, value: float = 1.0) -> list[list[float]]:
    return [[value] * cols for _row in range(rows)]


def _sized(n: int, d: int, h: int, dk: int, dv: int, dff: int, rope: bool) -> dict[str, object]:
    return {
        "x": _filled(n, d),
        "ln1_gamma": [1.0] * d,
        "ln1_beta": [0.0] * d,
        "ln1_epsilon": 3,
        "ln2_gamma": [1.0] * d,
        "ln2_beta": [0.0] * d,
        "ln2_epsilon": 3,
        "w_q": _filled(h * d, dk),
        "w_k": _filled(h * d, dk),
        "w_v": _filled(h * d, dv),
        "w_o": _filled(h * dv, d),
        "w1": _filled(d, dff),
        "b1": [0.0] * dff,
        "w2": _filled(dff, d),
        "b2": [0.0] * d,
        "rope": rope,
    }


def _oracle(theta: float) -> tuple[float, tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    attention = 1.0 / (1.0 + math.exp(math.sqrt(2.0) * (1.0 + math.cos(theta))))
    residual = 2.0 * attention - 2.0
    attention_state = ((2.0, -2.0), (residual, -residual))
    cell = (
        (2.0 + 2.0 / math.sqrt(7.0), -2.0),
        (residual, -residual - residual / math.sqrt(residual * residual + 3.0)),
    )
    return attention, attention_state, cell


def _close(actual: tuple[tuple[float, ...], ...], expected: tuple[tuple[float, ...], ...]) -> None:
    assert len(actual) == len(expected)
    for actual_row, expected_row in zip(actual, expected, strict=True):
        assert len(actual_row) == len(expected_row)
        for actual_value, expected_value in zip(actual_row, expected_row, strict=True):
            assert math.isclose(actual_value, expected_value, rel_tol=1e-12, abs_tol=1e-12)


@pytest.fixture
def primitive_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counts = {"norm": 0, "softmax": 0, "ffn": 0, "rotate": 0}

    def _watch(module: object, name: str, key: str) -> None:
        original = getattr(module, name)

        def _counted(*args: object, **kwargs: object) -> object:
            counts[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, _counted)

    _watch(normalization, "layer_norm_row", "norm")
    _watch(causal_attention, "masked_softmax", "softmax")
    _watch(relu_ffn, "position_wise_relu", "ffn")
    _watch(rope_geometry, "_rotate", "rotate")
    return counts


@pytest.mark.parametrize(("rope", "theta"), [(True, 1.0), (False, 0.0)])
def test_tv03_pre_norm_cell_matches_the_rope_oracles(rope: bool, theta: float) -> None:
    estimate = estimate_pre_norm_cell(_reference(rope))
    attention, attention_state, cell = _oracle(theta)
    assert len(estimate.attention_residual) == 2 and len(estimate.attention_residual[0]) == 2
    assert len(estimate.cell_output) == 2 and len(estimate.cell_output[0]) == 2
    assert estimate.head_weights[0][0] == (1.0, 0.0)
    assert estimate.head_weights[0][0][1] == 0.0
    assert estimate.causal_permissions[0][0] == (True, False)
    assert math.isclose(estimate.head_weights[0][1][0], attention, rel_tol=1e-12, abs_tol=1e-12)
    _close(estimate.attention_residual, attention_state)
    _close(estimate.cell_output, cell)


@pytest.mark.parametrize("rope", [True, False])
def test_tv03_pre_norm_prefix_is_invariant(rope: bool) -> None:
    full = estimate_pre_norm_cell(_reference(rope))
    prefix = estimate_pre_norm_cell(_reference(rope) | {"x": [[1, -1]]})
    assert prefix.head_weights[0][0] == (1.0,)
    assert full.head_weights[0][0][0] == prefix.head_weights[0][0][0]
    for attribute in (
        "ln1",
        "attention_output",
        "attention_residual",
        "ln2",
        "ffn_output",
        "cell_output",
    ):
        _close((getattr(full, attribute)[0],), (getattr(prefix, attribute)[0],))


def test_tv03_pre_norm_two_heads_average_to_the_one_head_oracle() -> None:
    single = estimate_pre_norm_cell(_reference(True))
    stacked = [[1, 0], [0, 1], [1, 0], [0, 1]]
    multi = estimate_pre_norm_cell(
        _reference(True)
        | {
            "w_q": stacked,
            "w_k": stacked,
            "w_v": stacked,
            "w_o": [[0.5, 0], [0, 0.5], [0.5, 0], [0, 0.5]],
        }
    )
    assert multi.head_count == 2
    assert len(multi.head_weights) == 2
    assert all(len(weights) == 2 and len(weights[0]) == 2 for weights in multi.head_weights)
    _close(multi.head_weights[0], single.head_weights[0])
    _close(multi.head_weights[1], single.head_weights[0])
    _close(multi.attention_residual, single.attention_residual)
    _close(multi.cell_output, single.cell_output)


def test_tv03_zero_branches_leave_the_residuals_equal_to_x() -> None:
    estimate = estimate_pre_norm_cell(
        _reference(False)
        | {"w_o": [[0, 0], [0, 0]], "w2": [[0, 0], [0, 0]], "b2": [0, 0]}
    )
    assert estimate.attention_output == ((0.0, 0.0), (0.0, 0.0))
    assert estimate.ffn_output == ((0.0, 0.0), (0.0, 0.0))
    assert estimate.attention_residual == ((1.0, -1.0), (-1.0, 1.0))
    assert estimate.cell_output == ((1.0, -1.0), (-1.0, 1.0))


def test_tv03_odd_key_width_depends_on_rope(primitive_calls: dict[str, int]) -> None:
    odd = _sized(1, 1, 1, 1, 1, 1, False)
    accepted = estimate_pre_norm_cell(odd)
    assert accepted.key_dimension == 1 and accepted.cell_output
    assert primitive_calls["norm"] > 0 and primitive_calls["rotate"] == 0
    for key in primitive_calls:
        primitive_calls[key] = 0
    with pytest.raises(ContractViolation, match="even Q/K head width") as caught:
        estimate_pre_norm_cell(odd | {"rope": True})
    assert caught.value.code == "INVALID_PARAMETER"
    assert primitive_calls == {"norm": 0, "softmax": 0, "ffn": 0, "rotate": 0}


def test_tv03_pre_norm_accepts_declared_boundaries_and_rejects_the_next_ones(
    primitive_calls: dict[str, int],
) -> None:
    accepted_input = estimate_pre_norm_cell(_sized(1, 3, 1, 4, 4, 4, False))
    accepted_work = estimate_pre_norm_cell(_sized(2, 2, 2, 2, 2, 2, True))
    assert accepted_input.model_dimension == 3
    assert accepted_work.head_count == 2
    assert primitive_calls["norm"] > 0 and primitive_calls["ffn"] > 0
    assert primitive_calls["softmax"] > 0 and primitive_calls["rotate"] > 0
    for key in primitive_calls:
        primitive_calls[key] = 0
    rejected = (
        (_sized(2, 3, 2, 1, 4, 2, False), "element bound"),
        (_sized(3, 1, 1, 4, 4, 2, False), "transformer work"),
        (_sized(2, 1, 2, 1, 4, 4, False), "transformer storage"),
        (_sized(2, 2, 2, 1, 1, 3, False), "serialized transformer"),
    )
    for request, message in rejected:
        with pytest.raises(ContractViolation, match=message) as caught:
            estimate_pre_norm_cell(request)
        assert caught.value.code == "INVALID_PARAMETER"
    assert primitive_calls == {"norm": 0, "softmax": 0, "ffn": 0, "rotate": 0}


@pytest.mark.parametrize(
    "overrides",
    [
        {"x": []},
        {"x": [[1, -1], [1]]},
        {"x": [[True, False], [False, True]]},
        {"x": [["1", "-1"], ["-1", "1"]]},
        {"x": None},
        {"w_q": [[float("nan"), 0], [0, 1]]},
        {"ln1_epsilon": float("inf")},
        {"rope": "true"},
        {"rope": 1},
        {"ln1_gamma": [2]},
        {"w_o": [[1, 0, 0], [0, 1, 0]]},
        {"w2": [[1], [0]]},
        {"b2": [0]},
        {"w_k": [[1, 0, 0], [0, 1, 0]]},
        {"x": [[1_000_001, -1], [-1, 1]]},
        {"x": _filled(5, 1), "w_q": [[1]], "w_k": [[1]], "w_v": [[1]], "w_o": [[1]], "w1": [[1]], "b1": [0], "w2": [[1]], "b2": [0], "ln1_gamma": [1], "ln1_beta": [0], "ln2_gamma": [1], "ln2_beta": [0]},
    ],
)
def test_tv03_pre_norm_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    with pytest.raises(ContractViolation) as caught:
        estimate_pre_norm_cell(_reference(False) | overrides)
    assert caught.value.code == "INVALID_PARAMETER"
