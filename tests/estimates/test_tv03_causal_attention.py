"""Independent causal-attention fixtures. Expected values are not estimator calls."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.causal_attention import estimate_causal_attention, masked_softmax

_RELATIVE = 1e-12
_ABSOLUTE = 1e-12
_X = [[1, 0], [0, 1]]
_WQ = [[0, 0, 0, 0], [1, 1, 1, 1]]
_WK = [[1, 1, 1, 1], [0, 0, 0, 0]]
_WV = [[4, 7], [2, 5]]


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE)


def _fixture(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {"x": _X, "w_q": _WQ, "w_k": _WK, "w_v": _WV}
    values.update(overrides)
    return values


def test_tv03_reference_causal_attention_matches_the_independent_fixture() -> None:
    estimate = estimate_causal_attention(_fixture())
    probability = 1 / (1 + math.exp(-2))
    assert estimate.key_dimension == 4
    assert estimate.value_dimension == 2
    assert len(estimate.output) == 2 and len(estimate.output[0]) == 2
    assert estimate.scores == ((0.0, 0.0), (2.0, 0.0))
    assert estimate.mask == ((True, False), (True, True))
    assert estimate.weights[0] == (1.0, 0.0)
    _close(estimate.weights[1][0], probability)
    _close(estimate.weights[1][1], 1 - probability)
    assert estimate.output[0] == (4.0, 7.0)
    _close(estimate.output[1][0], 2 + 2 * probability)
    _close(estimate.output[1][1], 5 + 2 * probability)
    mask_table = next(item for item in estimate.outputs if item.output_id == "causal_mask")
    assert mask_table.table is not None
    assert [row[2].value for row in mask_table.table.rows] == [1, 0, 1, 1]


def test_tv03_distinct_dimensions_and_incompatible_projections() -> None:
    estimate = estimate_causal_attention(
        {
            "x": [[1.0, 0.0, 0.5], [0.0, 1.0, -0.5]],
            "w_q": [[1.0], [0.0], [0.5]],
            "w_k": [[0.0], [1.0], [-0.5]],
            "w_v": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        }
    )
    assert (estimate.model_dimension, estimate.key_dimension, estimate.value_dimension) == (3, 1, 4)
    assert len(estimate.output) == 2 and len(estimate.output[0]) == 4
    with pytest.raises(ContractViolation, match="must match d") as rows:
        estimate_causal_attention(_fixture(w_q=[[1, 0, 0, 0]]))
    assert rows.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="output dimensions must match") as columns:
        estimate_causal_attention(_fixture(w_k=[[1, 1], [0, 0]]))
    assert columns.value.code == "INVALID_PARAMETER"


def test_tv03_prefix_outputs_are_invariant_to_the_suffix() -> None:
    query = [[1.0, 0.5], [-0.5, 1.0]]
    key = [[0.5, 1.0], [1.0, -0.5]]
    value = [[1.0, 0.0], [0.0, 2.0]]
    prefix = [[1.0, 2.0], [0.5, -1.0]]
    full = estimate_causal_attention(
        {"x": [*prefix, [4.0, -3.0]], "w_q": query, "w_k": key, "w_v": value}
    )
    changed = estimate_causal_attention(
        {"x": [*prefix, [9.0, 8.0]], "w_q": query, "w_k": key, "w_v": value}
    )
    earlier = estimate_causal_attention({"x": prefix, "w_q": query, "w_k": key, "w_v": value})
    assert full.weights[0][:2] == earlier.weights[0]
    assert full.weights[1][:2] == earlier.weights[1]
    assert full.output[0] == earlier.output[0]
    assert full.output[1] == earlier.output[1]
    assert changed.weights[0][:2] == full.weights[0][:2]
    assert changed.weights[1][:2] == full.weights[1][:2]
    assert changed.output[0] == full.output[0]
    assert changed.output[1] == full.output[1]
    assert full.weights[2] != changed.weights[2]


def test_tv03_stable_softmax_masks_before_normalization() -> None:
    stable = masked_softmax([[1000.0, 1001.0]], [[True, True]])
    larger = 1 / (1 + math.exp(-1))
    smaller = math.exp(-1) / (1 + math.exp(-1))
    assert all(math.isfinite(weight) for weight in stable[0])
    _close(sum(stable[0]), 1.0)
    _close(stable[0][0], smaller)
    _close(stable[0][1], larger)
    masked = masked_softmax([[1000.0, 1001.0, 5000.0]], [[True, True, False]])
    assert masked[0][2] == 0.0
    _close(masked[0][0], stable[0][0])
    _close(masked[0][1], stable[0][1])
    _close(sum(masked[0]), 1.0)
    with pytest.raises(ContractViolation, match="no permitted keys") as caught:
        masked_softmax([[3.0, 4.0]], [[False, False]])
    assert caught.value.code == "INVALID_PARAMETER"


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
        {"x": [[1_000_001, 0], [0, 1]]},
        {"x": [[1.0] * 9]},
        {"x": [[1.0] * 8] * 4, "w_q": [[1.0] * 8] * 8, "w_k": [[1.0] * 8] * 8, "w_v": [[1.0] * 8] * 8},
        {"x": [[1.0]] * 8, "w_q": [[1.0]], "w_k": [[1.0]], "w_v": [[1.0]]},
    ],
)
def test_tv03_attention_rejects_invalid_inputs_and_limits(overrides: dict[str, object]) -> None:
    with pytest.raises(ContractViolation) as caught:
        estimate_causal_attention(_fixture(**overrides))
    assert caught.value.code == "INVALID_PARAMETER"
