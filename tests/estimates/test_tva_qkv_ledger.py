"""Exact Q, K, V projections and raw QK transpose scores."""

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import LEDGER_EXPERIMENT_ID
from utm_lab.estimates.qkv_projection_shape_ledger import (
    estimate_qkv_ledger,
    resolve_qkv_ledger,
)

_X = [[1, 2], [-1, 1], [0, 1]]
_WQ = [[1, 0], [1, 1]]
_WK = [[0, 2], [1, -1]]
_WV = [[2], [-1]]
_EVIDENCE = (
    "3x2|2x2|2x2|2x1|3x2|3x2|3x1|3x3|"
    "3,2;0,1;1,1|2,0;1,-3;1,-1|0;-3;-1|"
    "6,-3,1;0,-3,-1;2,-2,0|"
    "0:1,2=3;1:-1,1=0;2:0,1=1|"
    "0:0,2=2;1:0,1=1;2:0,1=1|"
    "0:2,-2=0;1:-2,-1=-3;2:0,-1=-1"
)


def _payload(inputs, query, key, value):
    return {
        "inputs": inputs,
        "query_weights": query,
        "key_weights": key,
        "value_weights": value,
    }


def test_reference_ledger_keeps_token_order_and_raw_scores() -> None:
    inputs = [list(row) for row in _X]
    query = [list(row) for row in _WQ]
    key = [list(row) for row in _WK]
    value = [list(row) for row in _WV]
    result = estimate_qkv_ledger(_payload(inputs, query, key, value))
    assert inputs == _X and query == _WQ and key == _WK and value == _WV
    assert result.query == ((3, 2), (0, 1), (1, 1))
    assert result.key == ((2, 0), (1, -3), (1, -1))
    assert result.value == ((0,), (-3,), (-1,))
    assert result.scores == ((6, -3, 1), (0, -3, -1), (2, -2, 0))
    assert result.shapes == (
        (3, 2),
        (2, 2),
        (2, 2),
        (2, 1),
        (3, 2),
        (3, 2),
        (3, 1),
        (3, 3),
    )
    assert result.evidence == _EVIDENCE


def test_narrow_zero_cancelled_and_permuted_batches() -> None:
    one = estimate_qkv_ledger(_payload([[1, 2]], _WQ, _WK, _WV))
    assert one.query == ((3, 2),) and one.scores == ((6,),)
    assert one.shapes[0] == (1, 2) and one.shapes[-1] == (1, 1)
    channel = estimate_qkv_ledger(
        _payload(_X, [[1], [1]], [[0], [1]], _WV),
    )
    assert channel.query == ((3,), (0,), (1,))
    assert channel.key == ((2,), (1,), (1,))
    assert channel.scores[0] == (6, 3, 3)
    zeros = estimate_qkv_ledger(
        _payload([[1, 2]], [[0, 0], [0, 0]], [[0, 0], [0, 0]], [[0], [0]]),
    )
    assert zeros.query == ((0, 0),) and zeros.scores == ((0,),) and zeros.value == ((0,),)
    cancelled = estimate_qkv_ledger(
        _payload([[1, -1]], [[4], [4]], [[5], [5]], [[7], [7]]),
    )
    assert cancelled.query == ((0,),) and cancelled.key == ((0,),) and cancelled.value == ((0,),)
    assert cancelled.scores == ((0,),)
    order = [2, 0, 1]
    permuted = estimate_qkv_ledger(_payload([_X[index] for index in order], _WQ, _WK, _WV))
    original = estimate_qkv_ledger(_payload(_X, _WQ, _WK, _WV))
    assert permuted.query == tuple(original.query[index] for index in order)
    assert permuted.key == tuple(original.key[index] for index in order)
    assert permuted.value == tuple(original.value[index] for index in order)
    assert permuted.scores == tuple(
        tuple(original.scores[left][right] for right in order) for left in order
    )


def test_bounds_maximum_shape_and_reentry() -> None:
    bounded = estimate_qkv_ledger(
        _payload(
            [[-100, 100]],
            [[100], [-100]],
            [[-100], [100]],
            [[100], [-100]],
        )
    )
    assert bounded.query == ((-20000,),)
    assert bounded.key == ((20000,),)
    assert bounded.value == ((-20000,),)
    assert bounded.scores == ((-400000000,),)
    block = [[1, 1, 1, 1] for _ in range(4)]
    wide = estimate_qkv_ledger(_payload(block, block, block, [[1] for _ in range(4)]))
    assert wide.shapes[4] == (4, 4) and wide.query[0][0] == 4
    experiment = next(
        item for item in load_catalog().discover() if item.experiment_id == LEDGER_EXPERIMENT_ID
    )
    resolved = resolve_qkv_ledger(experiment, _payload(_X, _WQ, _WK, _WV))
    assert resolve_qkv_ledger(experiment, resolved) == resolved


def test_preflight_rejects_invalid_batches_before_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.qkv_projection_shape_ledger.evaluate_qkv_ledger",
        rejected,
    )
    payloads = [
        {},
        {**_payload(_X, _WQ, _WK, _WV), "note": "extra"},
        _payload([[True, 1]], _WQ, _WK, _WV),
        _payload([[1.0, 1]], _WQ, _WK, _WV),
        _payload([["1", 1]], _WQ, _WK, _WV),
        _payload([[101, 0]], _WQ, _WK, _WV),
        _payload([[-101, 0]], _WQ, _WK, _WV),
        _payload([[1, 2], [3]], _WQ, _WK, _WV),
        _payload([], _WQ, _WK, _WV),
        _payload([[]], [[1], [1]], [[1], [1]], [[1], [1]]),
        _payload([[1] * 5], [[1]] * 5, [[1]] * 5, [[1]] * 5),
        _payload(_X, [[1, 0]], _WK, _WV),
        _payload(_X, _WQ, [[0], [1]], _WV),
        {"query_weights": _WQ, "key_weights": _WK, "value_weights": _WV},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_qkv_ledger(payload)
    assert calls == []
