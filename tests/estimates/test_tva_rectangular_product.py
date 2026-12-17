"""Exact rectangular products, operation counts, and the transpose identity."""

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import PRODUCT_EXPERIMENT_ID
from utm_lab.estimates.rectangular_matrix_product import estimate_rectangular_product

_WORKED = (
    "2x2|2x2|2x2|2|8|4|17,23;39,53|"
    "0,0,0:5;0,0,1:12;0,1,0:7;0,1,1:16;1,0,0:15;1,0,1:24;1,1,0:21;1,1,1:32"
)
_RECTANGULAR = (
    "2x3|3x2|2x2|3|12|8|58,64;139,154|"
    "0,0,0:7;0,0,1:18;0,0,2:33;0,1,0:8;0,1,1:20;0,1,2:36;"
    "1,0,0:28;1,0,1:45;1,0,2:66;1,1,0:32;1,1,1:50;1,1,2:72"
)


def _transpose(matrix: list[list[int]]) -> list[list[int]]:
    return [list(column) for column in zip(*matrix, strict=True)]


def test_worked_example_and_rectangular_reference() -> None:
    left = [[1, 2], [3, 4]]
    right = [[5, 7], [6, 8]]
    worked = estimate_rectangular_product({"left": left, "right": right})
    assert left == [[1, 2], [3, 4]] and right == [[5, 7], [6, 8]]
    assert worked.product == ((17, 23), (39, 53))
    assert worked.multiplication_count == 8 and worked.addition_count == 4
    assert worked.terms[0] == (0, 0, 0, 5) and worked.terms[1] == (0, 0, 1, 12)
    assert worked.evidence == _WORKED
    wide_left = [[1, 2, 3], [4, 5, 6]]
    wide_right = [[7, 8], [9, 10], [11, 12]]
    rectangular = estimate_rectangular_product({"left": wide_left, "right": wide_right})
    assert rectangular.output_rows == 2 and rectangular.output_cols == 2
    assert rectangular.contraction == 3
    assert rectangular.product == ((58, 64), (139, 154))
    assert rectangular.multiplication_count == 12 and rectangular.addition_count == 8
    assert rectangular.evidence == _RECTANGULAR


def test_shapes_identity_zero_and_signed_cancellation() -> None:
    wide = estimate_rectangular_product({"left": [[1], [2]], "right": [[3, 4, 5]]})
    assert wide.output_rows == 2 and wide.output_cols == 3
    assert wide.product == ((3, 4, 5), (6, 8, 10))
    assert wide.addition_count == 0
    inner = estimate_rectangular_product({"left": [[1, 2, 3]], "right": [[4], [5], [6]]})
    assert inner.output_rows == 1 and inner.output_cols == 1
    assert inner.product == ((32,),)
    assert inner.multiplication_count == 3 and inner.addition_count == 2
    outer = estimate_rectangular_product({"left": [[1], [2], [3]], "right": [[4, 5]]})
    assert outer.product == ((4, 5), (8, 10), (12, 15))
    assert outer.output_rows == 3 and outer.output_cols == 2 and outer.addition_count == 0
    identity = estimate_rectangular_product(
        {"left": [[1, 0], [0, 1]], "right": [[1, 2], [3, 4]]}
    )
    assert identity.product == ((1, 2), (3, 4))
    zeros = estimate_rectangular_product({"left": [[0, 0], [0, 0]], "right": [[5, 7], [6, 8]]})
    assert zeros.product == ((0, 0), (0, 0))
    cancelled = estimate_rectangular_product({"left": [[1, -1]], "right": [[4], [4]]})
    assert cancelled.product == ((0,),) and cancelled.terms == ((0, 0, 0, 4), (0, 0, 1, -4))


def test_transpose_identity_bounds_and_reentry() -> None:
    left = [[1, 2, 3], [4, 5, 6]]
    right = [[7, 8], [9, 10], [11, 12]]
    forward = estimate_rectangular_product({"left": left, "right": right})
    reverse = estimate_rectangular_product({"left": _transpose(right), "right": _transpose(left)})
    transposed = tuple(tuple(row) for row in _transpose([list(row) for row in forward.product]))
    assert reverse.product == transposed
    filled = [[100, 100, 100, 100] for _ in range(4)]
    maximum = estimate_rectangular_product({"left": filled, "right": filled})
    assert maximum.output_rows == 4 and maximum.output_cols == 4
    assert maximum.product[0][0] == 40000
    assert maximum.multiplication_count == 64 and maximum.addition_count == 48
    ends = estimate_rectangular_product({"left": [[-100, 100]], "right": [[100], [-100]]})
    assert ends.product == ((-20000,),)
    experiment = next(
        item
        for item in load_catalog().discover()
        if item.experiment_id == PRODUCT_EXPERIMENT_ID
    )
    from utm_lab.estimates.rectangular_matrix_product import resolve_rectangular_product

    resolved = resolve_rectangular_product(experiment, {"left": left, "right": right})
    assert resolve_rectangular_product(experiment, resolved) == resolved


def test_preflight_rejects_invalid_matrices_before_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.rectangular_matrix_product.evaluate_rectangular_product",
        rejected,
    )
    payloads = [
        {},
        {"left": [[1]], "note": "extra"},
        {"left": [[True]], "right": [[1]]},
        {"left": [[1.0]], "right": [[1]]},
        {"left": [["1"]], "right": [[1]]},
        {"left": [[1, 101]], "right": [[1], [1]]},
        {"left": [[-101]], "right": [[1]]},
        {"left": [[1, 2], [3]], "right": [[1], [1]]},
        {"left": [], "right": [[1]]},
        {"left": [[]], "right": [[1]]},
        {"left": [[1, 2, 3, 4, 5]], "right": [[1], [1], [1], [1], [1]]},
        {"left": [[1]] * 5, "right": [[1, 1, 1, 1, 1]]},
        {"left": [[1, 2]], "right": [[1]]},
        {"left": None, "right": [[1]]},
        {"right": [[1]]},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_rectangular_product(payload)
    assert calls == []
