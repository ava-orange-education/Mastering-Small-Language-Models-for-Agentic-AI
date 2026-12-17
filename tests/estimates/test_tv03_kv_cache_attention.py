"""Independent full-path and KV-cache oracles. Scores are not production calls."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import transformer_cell
from utm_lab.estimates.kv_cache_attention import (
    RunLocalKvCache,
    estimate_kv_cache_attention,
)

_X = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
_VALUES = ((2.0,), (5.0,), (7.0,))


def _request(rope: bool, prefix: int, **overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "x": [[1, 0], [0, 1], [1, 1]],
        "w_q": [[1, 0], [0, 1]],
        "w_k": [[1, 0], [0, 1]],
        "w_v": [[2], [5]],
        "prefix_length": prefix,
        "rope": rope,
    }
    values.update(overrides)
    return values


def _filled(rows: int, cols: int, value: float = 1.0) -> list[list[float]]:
    return [[value] * cols for _row in range(rows)]


def _sized(n: int, d: int, dk: int, dv: int, prefix: int, rope: bool) -> dict[str, object]:
    return {
        "x": _filled(n, d),
        "w_q": _filled(d, dk),
        "w_k": _filled(d, dk),
        "w_v": _filled(d, dv),
        "prefix_length": prefix,
        "rope": rope,
    }


def _oracle(theta: float) -> tuple[tuple[float, ...], ...]:
    raw = (
        (1.0,),
        (-math.sin(theta), 1.0),
        (
            math.cos(2.0 * theta) - math.sin(2.0 * theta),
            math.sin(theta) + math.cos(theta),
            2.0,
        ),
    )
    values = (2.0, 5.0, 7.0)
    scale = 1.0 / math.sqrt(2.0)
    rows: list[tuple[float, ...]] = []
    for scores in raw:
        scaled = [score * scale for score in scores]
        peak = max(scaled)
        terms = [math.exp(score - peak) for score in scaled]
        total = sum(terms)
        weights = [term / total for term in terms]
        rows.append((sum(weight * values[index] for index, weight in enumerate(weights)),))
    return tuple(rows)


def _rotated_key(token: tuple[float, float], position: int, theta: float) -> tuple[float, float]:
    angle = position * theta
    abscissa, ordinate = token
    return (
        abscissa * math.cos(angle) - ordinate * math.sin(angle),
        abscissa * math.sin(angle) + ordinate * math.cos(angle),
    )


def _close(actual: tuple[tuple[float, ...], ...], expected: tuple[tuple[float, ...], ...]) -> None:
    assert len(actual) == len(expected)
    for actual_row, expected_row in zip(actual, expected, strict=True):
        assert len(actual_row) == len(expected_row)
        for actual_value, expected_value in zip(actual_row, expected_row, strict=True):
            assert math.isclose(actual_value, expected_value, rel_tol=1e-12, abs_tol=1e-12)


@pytest.fixture
def projections(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[float, ...], ...]]:
    seen: list[tuple[tuple[float, ...], ...]] = []
    original = transformer_cell._matmul

    def _recorded(left: object, right: object) -> object:
        seen.append(tuple(tuple(float(item) for item in row) for row in left))  # type: ignore[arg-type]
        return original(left, right)  # type: ignore[arg-type]

    monkeypatch.setattr(transformer_cell, "_matmul", _recorded)
    return seen


@pytest.mark.parametrize(("rope", "theta"), [(True, 1.0), (False, 0.0)])
@pytest.mark.parametrize("prefix", [1, 2])
def test_tv03_both_paths_match_the_independent_oracle(rope: bool, theta: float, prefix: int) -> None:
    estimate = estimate_kv_cache_attention(_request(rope, prefix))
    expected = _oracle(theta)
    assert len(estimate.full_output) == 3 and len(estimate.full_output[0]) == 1
    assert len(estimate.cached_output) == 3 and len(estimate.cached_output[0]) == 1
    _close(estimate.full_output, expected)
    _close(estimate.cached_output, expected)
    observed = max(
        abs(left - right)
        for full_row, cached_row in zip(estimate.full_output, estimate.cached_output, strict=True)
        for left, right in zip(full_row, cached_row, strict=True)
    )
    assert estimate.max_abs_difference == observed
    for query, row in enumerate(estimate.full_weights):
        for key, weight in enumerate(row):
            if key > query:
                assert weight == 0.0
                assert estimate.causal_permissions[query][key] is False


@pytest.mark.parametrize(("rope", "theta", "prefix", "lengths"), [(True, 1.0, 1, (1, 2, 3)), (True, 1.0, 2, (2, 3)), (False, 0.0, 1, (1, 2, 3)), (False, 0.0, 2, (2, 3))])
def test_tv03_cache_appends_one_rotated_pair_and_keeps_the_prefix(
    rope: bool,
    theta: float,
    prefix: int,
    lengths: tuple[int, ...],
    projections: list[tuple[tuple[float, ...], ...]],
) -> None:
    estimate = estimate_kv_cache_attention(_request(rope, prefix))
    assert estimate.cache_lengths == lengths
    assert [len(keys) for keys in estimate.cache_keys] == list(lengths)
    for earlier, later in zip(estimate.cache_keys, estimate.cache_keys[1:], strict=False):
        assert later[: len(earlier)] == earlier
    for earlier, later in zip(estimate.cache_values, estimate.cache_values[1:], strict=False):
        assert later[: len(earlier)] == earlier
    final_keys = estimate.cache_keys[-1]
    final_values = estimate.cache_values[-1]
    for position, (token, key, value) in enumerate(zip(_X, final_keys, final_values, strict=True)):
        _close((key,), (_rotated_key(token, position, theta),))
        assert value == _VALUES[position]
    assert [batch.rows for batch in estimate.projection_batches] == projections
    full = [batch for batch in estimate.projection_batches if batch.path == "full"]
    cached = [batch for batch in estimate.projection_batches if batch.path == "cached"]
    assert [batch.projection for batch in full] == ["q", "k", "v"]
    assert all(batch.token_indexes == (0, 1, 2) and batch.rows == _X for batch in full)
    assert [batch.token_indexes for batch in cached[:3]] == [tuple(range(prefix))] * 3
    assert all(batch.rows == _X[:prefix] for batch in cached[:3])
    suffix = cached[3:]
    assert [batch.token_indexes for batch in suffix] == [(position,) for position in range(prefix, 3) for _name in ("q", "k", "v")]
    assert [batch.rows for batch in suffix] == [_X[position : position + 1] for position in range(prefix, 3) for _name in ("q", "k", "v")]


def test_tv03_a_second_run_cannot_see_the_first_cache() -> None:
    first = estimate_kv_cache_attention(_request(True, 1))
    second = estimate_kv_cache_attention(_request(False, 2, x=[[0, 1], [1, 0], [0, 0]]))
    assert first.cache_values[-1] == _VALUES
    assert second.cache_values[-1] != first.cache_values[-1]
    assert first.cache_keys is not second.cache_keys


def test_tv03_cache_rejects_invalid_appends_before_growing() -> None:
    cache = RunLocalKvCache(token_capacity=1, key_dimension=1, value_dimension=1)
    cache.begin_prefill(1)
    cache.append((1.0,), (2.0,), 0)
    with pytest.raises(ContractViolation, match="before append") as capacity:
        cache.append((1.0,), (2.0,), 1)
    assert capacity.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="next absolute position") as position:
        cache.append((1.0,), (2.0,), 2)
    assert position.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="shapes") as shape:
        cache.append((1.0, 0.0), (2.0,), 1)
    assert shape.value.code == "INVALID_PARAMETER"
    cache._keys.append((1.0,))
    with pytest.raises(ContractViolation, match="lengths") as lengths:
        cache.append((1.0,), (2.0,), 1)
    assert lengths.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="before prefill") as prefill:
        RunLocalKvCache(4, 2, 2).begin_prefill(1)
    assert prefill.value.code == "INVALID_PARAMETER"


def test_tv03_kv_cache_accepts_declared_boundaries_and_rejects_the_next_ones(
    projections: list[tuple[tuple[float, ...], ...]],
) -> None:
    accepted = estimate_kv_cache_attention(_sized(2, 4, 2, 2, 1, False))
    assert accepted.token_count == 2 and projections
    projections.clear()
    rejected = (
        (_sized(2, 4, 4, 1, 1, False), "element bound"),
        (_sized(2, 4, 2, 2, 1, True), "kv-cache work"),
        (_sized(4, 1, 1, 1, 1, False), "kv-cache storage"),
        (_sized(2, 1, 1, 4, 1, False), "kv-cache capacity"),
        (_sized(3, 1, 1, 2, 1, False), "serialized kv-cache"),
    )
    for request, message in rejected:
        with pytest.raises(ContractViolation, match=message) as caught:
            estimate_kv_cache_attention(request)
        assert caught.value.code == "INVALID_PARAMETER"
    assert projections == []


def test_tv03_odd_key_width_depends_on_rope(projections: list[object]) -> None:
    accepted = estimate_kv_cache_attention(_sized(2, 1, 1, 1, 1, False))
    assert accepted.key_dimension == 1 and projections
    projections.clear()
    with pytest.raises(ContractViolation, match="even key width") as caught:
        estimate_kv_cache_attention(_sized(2, 1, 1, 1, 1, True))
    assert caught.value.code == "INVALID_PARAMETER"
    assert projections == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"x": [[1, 0]]},
        {"x": []},
        {"x": [[1, 0], [0]]},
        {"x": [[True, False], [False, True], [True, True]]},
        {"x": [["1", "0"], ["0", "1"], ["1", "1"]]},
        {"x": None},
        {"w_q": [[float("nan"), 0], [0, 1]]},
        {"rope": "true"},
        {"rope": 1},
        {"prefix_length": 0},
        {"prefix_length": 3},
        {"prefix_length": True},
        {"w_k": [[1, 0, 0], [0, 1, 0]]},
        {"w_v": [[2, 0], [5, 0], [0, 1]]},
        {"x": [[1_000_001, 0], [0, 1], [1, 1]]},
    ],
)
def test_tv03_kv_cache_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    with pytest.raises(ContractViolation) as caught:
        estimate_kv_cache_attention(_request(False, 1) | overrides)
    assert caught.value.code == "INVALID_PARAMETER"
