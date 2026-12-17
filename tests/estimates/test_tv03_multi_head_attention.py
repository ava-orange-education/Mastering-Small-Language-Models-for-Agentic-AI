"""Independent multi-head attention fixtures. Expected values are not estimator calls."""

import math

import numpy as np
import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.causal_attention import estimate_causal_attention
from utm_lab.estimates.multi_head_attention import estimate_multi_head_attention

_RELATIVE = 1e-12
_ABSOLUTE = 1e-12
_X = [[1, 0], [0, 1]]
_HEAD_1 = {"w_q": [[0], [0]], "w_k": [[0], [0]], "w_v": [[2, 4], [6, 8]]}
_HEAD_2 = {"w_q": [[0], [1]], "w_k": [[1], [0]], "w_v": [[1, 3], [5, 7]]}
_WO = [[1, 0], [0, 1], [1, 0], [0, -1]]


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE)


def _rows_close(actual: tuple[tuple[float, ...], ...], expected: tuple[tuple[float, ...], ...]) -> None:
    assert len(actual) == len(expected)
    for actual_row, expected_row in zip(actual, expected, strict=True):
        assert len(actual_row) == len(expected_row)
        for actual_value, expected_value in zip(actual_row, expected_row, strict=True):
            _close(actual_value, expected_value)


def _request(*heads: dict[str, list[list[float]]], x: list[list[float]] | None = None, w_o: list[list[float]] | None = None) -> dict[str, object]:
    return {"x": _X if x is None else x, "heads": list(heads), "w_o": _WO if w_o is None else w_o}


def _head_work(tokens: int, model: int, key: int, value: int) -> int:
    return (
        2 * tokens * model * key
        + tokens * model * value
        + tokens * tokens * key
        + tokens * tokens * value
    )


def _aggregate_work(tokens: int, model: int, key: int, value: int, heads: int) -> int:
    return heads * _head_work(tokens, model, key, value) + tokens * (heads * value) * model


def _filled(rows: int, cols: int, value: float = 1.0) -> list[list[float]]:
    return [[value] * cols for _row in range(rows)]


def test_tv03_reference_multi_head_attention_matches_the_independent_fixture() -> None:
    estimate = estimate_multi_head_attention(_request(_HEAD_1, _HEAD_2))
    probability = 1 / (1 + math.exp(-1))
    expected_h = (
        (2.0, 4.0, 1.0, 3.0),
        (4.0, 6.0, 5 - 4 * probability, 7 - 4 * probability),
    )
    expected_output = (
        (3.0, 1.0),
        (9 - 4 * probability, -1 + 4 * probability),
    )
    assert estimate.head_count == 2
    assert len(estimate.concatenated) == 2 and len(estimate.concatenated[0]) == 4
    assert len(estimate.output) == 2 and len(estimate.output[0]) == 2
    assert estimate.feature_blocks == ((0, 0, 2), (1, 2, 4))
    _rows_close(estimate.concatenated, expected_h)
    _rows_close(estimate.output, expected_output)


def test_tv03_swapped_head_order_changes_the_feature_blocks() -> None:
    swapped = estimate_multi_head_attention(_request(_HEAD_2, _HEAD_1))
    assert swapped.feature_blocks == ((0, 0, 2), (1, 2, 4))
    assert swapped.concatenated[0] == (1.0, 3.0, 2.0, 4.0)
    assert swapped.output[0] == (3.0, -1.0)


def test_tv03_one_head_with_identity_matches_single_head_output() -> None:
    single = estimate_causal_attention(
        {
            "x": _X,
            "w_q": [[0, 0, 0, 0], [1, 1, 1, 1]],
            "w_k": [[1, 1, 1, 1], [0, 0, 0, 0]],
            "w_v": [[4, 7], [2, 5]],
        }
    )
    multi = estimate_multi_head_attention(
        _request(
            {
                "w_q": [[0, 0, 0, 0], [1, 1, 1, 1]],
                "w_k": [[1, 1, 1, 1], [0, 0, 0, 0]],
                "w_v": [[4, 7], [2, 5]],
            },
            w_o=[[1, 0], [0, 1]],
        )
    )
    assert multi.head_count == 1
    assert multi.value_dimension == multi.model_dimension == 2
    _rows_close(multi.concatenated, single.output)
    _rows_close(multi.output, single.output)


def test_tv03_prefix_rows_are_invariant_to_the_suffix() -> None:
    prefix = [[1.0, 0.0], [0.0, 1.0]]
    heads = (
        {"w_q": [[1.0], [0.5]], "w_k": [[0.5], [1.0]], "w_v": [[1.0], [2.0]]},
        {"w_q": [[0.0], [1.0]], "w_k": [[1.0], [0.0]], "w_v": [[3.0], [-1.0]]},
    )
    projection = [[1.0, 0.0], [0.0, 1.0]]
    earlier = estimate_multi_head_attention(_request(*heads, x=prefix, w_o=projection))
    full = estimate_multi_head_attention(_request(*heads, x=[*prefix, [0.5, -1.0]], w_o=projection))
    changed = estimate_multi_head_attention(_request(*heads, x=[*prefix, [4.0, 2.0]], w_o=projection))
    _rows_close(full.concatenated[:2], earlier.concatenated)
    _rows_close(full.output[:2], earlier.output)
    _rows_close(changed.concatenated[:2], full.concatenated[:2])
    _rows_close(changed.output[:2], full.output[:2])
    assert changed.concatenated[2] != full.concatenated[2]


def test_tv03_malformed_projection_shapes_are_rejected() -> None:
    with pytest.raises(ContractViolation, match="must match d") as rows:
        estimate_multi_head_attention(_request({"w_q": [[0]], "w_k": [[0]], "w_v": [[2, 4]]}))
    assert rows.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="head dimensions must agree") as heads:
        estimate_multi_head_attention(
            _request(_HEAD_1, {"w_q": [[0, 1], [1, 0]], "w_k": [[1], [0]], "w_v": [[1, 3], [5, 7]]})
        )
    assert heads.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="h\\*d_v rows") as output_rows:
        estimate_multi_head_attention(_request(_HEAD_1, _HEAD_2, w_o=[[1, 0], [0, 1], [1, 0]]))
    assert output_rows.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="d columns") as output_columns:
        estimate_multi_head_attention(
            _request(_HEAD_1, _HEAD_2, w_o=[[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, -1, 0]])
        )
    assert output_columns.value.code == "INVALID_PARAMETER"


def test_tv03_aggregate_work_bound_rejects_before_head_computation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"count": 0}
    from utm_lab.estimates import causal_attention

    original = causal_attention._attend

    def _counted(*args: object, **kwargs: object) -> object:
        calls["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(causal_attention, "_attend", _counted)
    assert _aggregate_work(2, 4, 2, 2, 2) == 160
    assert _head_work(2, 4, 2, 2) <= 512
    boundary = {
        "w_q": _filled(4, 2),
        "w_k": _filled(4, 2),
        "w_v": _filled(4, 2),
    }
    accepted = estimate_multi_head_attention(
        _request(boundary, boundary, x=_filled(2, 4), w_o=_filled(4, 4))
    )
    assert accepted.head_count == 2
    assert calls["count"] == 2
    assert _head_work(2, 2, 8, 1) == 104
    assert _aggregate_work(2, 2, 8, 1, 1) == 108
    assert _aggregate_work(2, 2, 8, 1, 2) == 216
    one = {"w_q": _filled(2, 8), "w_k": _filled(2, 8), "w_v": _filled(2, 1)}
    alone = estimate_multi_head_attention(_request(one, x=_filled(2, 2), w_o=_filled(1, 2)))
    assert alone.head_count == 1
    calls["count"] = 0
    with pytest.raises(ContractViolation, match="aggregate attention work") as caught:
        estimate_multi_head_attention(_request(one, one, x=_filled(2, 2), w_o=_filled(2, 2)))
    assert caught.value.code == "INVALID_PARAMETER"
    assert calls["count"] == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"x": None},
        {"x": True},
        {"x": [["1", "0"], ["0", "1"]]},
        {"x": [[float("nan"), 0], [0, 1]]},
        {"x": [[float("inf"), 0], [0, 1]]},
        {"x": []},
        {"x": [[1, 0], [0]]},
        {"x": [[True, False], [False, True]]},
        {"heads": []},
        {"heads": [{"w_q": [[1_000_001], [0]], "w_k": [[0], [0]], "w_v": [[1], [1]]}]},
    ],
)
def test_tv03_multi_head_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    values = _request(_HEAD_1)
    values.update(overrides)
    with pytest.raises(ContractViolation) as caught:
        estimate_multi_head_attention(values)
    assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_fused_qkv_blocks_match_separate_projections() -> None:
    tokens = np.array([[1.0, 0.0, 2.0], [0.0, -1.0, 0.5]], dtype=np.float64)
    queries = [
        np.array([[1.0, 2.0], [0.0, -1.0], [3.0, 0.0]], dtype=np.float64),
        np.array([[0.0, 3.0], [1.0, 1.0], [-2.0, 2.0]], dtype=np.float64),
    ]
    keys = [
        np.array([[0.0, 1.0], [2.0, 0.0], [-1.0, 4.0]], dtype=np.float64),
        np.array([[4.0, 0.0], [0.0, -3.0], [1.0, 1.0]], dtype=np.float64),
    ]
    values = [
        np.array([[5.0], [-2.0], [1.0]], dtype=np.float64),
        np.array([[0.0], [2.0], [-1.0]], dtype=np.float64),
    ]
    key_dimension = 2
    value_dimension = 1
    assert key_dimension != value_dimension
    fused = np.concatenate([*queries, *keys, *values], axis=1)
    projected = tokens @ fused
    query_width = len(queries) * key_dimension
    key_width = len(keys) * key_dimension
    query_section = projected[:, :query_width]
    key_section = projected[:, query_width : query_width + key_width]
    value_section = projected[:, query_width + key_width :]
    for index, weight in enumerate(queries):
        recovered = query_section[:, index * key_dimension : (index + 1) * key_dimension]
        assert np.array_equal(recovered, tokens @ weight)
    for index, weight in enumerate(keys):
        recovered = key_section[:, index * key_dimension : (index + 1) * key_dimension]
        assert np.array_equal(recovered, tokens @ weight)
    for index, weight in enumerate(values):
        recovered = value_section[:, index * value_dimension : (index + 1) * value_dimension]
        assert np.array_equal(recovered, tokens @ weight)
