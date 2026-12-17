"""Exact indexed sum, product, and every tied extremum index."""

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import AGGREGATION_EXPERIMENT_ID
from utm_lab.estimates.finite_indexed_aggregation import (
    estimate_indexed_aggregation,
    resolve_indexed_aggregation,
)

_REFERENCE = "4|9|-150|-3|5|1|2,3|0:2;1:-3;2:5;3:5"
_PRODUCT = 100**8


def _cell(result, output_id):
    table = {item.output_id: item for item in result.outputs}[output_id].table
    return table.rows[0][0]


def _indices(result, output_id):
    table = {item.output_id: item for item in result.outputs}[output_id].table
    return [row[0].value for row in table.rows]


def _pairs(result):
    table = {item.output_id: item for item in result.outputs}["indexed_values"].table
    return [(row[0].value, row[1].value) for row in table.rows]


def test_reference_collection_keeps_every_maximum_index() -> None:
    values = [2, -3, 5, 5]
    result = estimate_indexed_aggregation({"values": values})
    assert values == [2, -3, 5, 5]
    assert result.count == 4 and result.total == 9 and result.product == -150
    assert result.minimum == -3 and result.maximum == 5
    assert result.argmin == (1,) and result.argmax == (2, 3)
    assert _pairs(result) == [(0, 2), (1, -3), (2, 5), (3, 5)]
    assert _indices(result, "argmax") == [2, 3]
    assert result.evidence == _REFERENCE


def test_finite_zero_stays_distinct_from_an_empty_domain() -> None:
    zeros = estimate_indexed_aggregation({"values": [0, 0]})
    assert zeros.total == 0 and zeros.product == 0
    assert zeros.minimum == 0 and zeros.maximum == 0
    assert zeros.argmin == (0, 1) and zeros.argmax == (0, 1)
    assert _cell(zeros, "minimum").state == "finite" and _cell(zeros, "minimum").value == 0
    single = estimate_indexed_aggregation({"values": [-4]})
    assert single.total == -4 and single.product == -4
    assert single.minimum == -4 and single.maximum == -4
    assert single.argmin == (0,) and single.argmax == (0,)
    tied = estimate_indexed_aggregation({"values": [-5, -2, -2]})
    assert tied.total == -9 and tied.product == -20
    assert tied.maximum == -2 and tied.argmax == (1, 2)
    empty = estimate_indexed_aggregation({"values": []})
    assert empty.count == 0 and empty.total == 0 and empty.product == 1
    assert empty.minimum is None and empty.maximum is None
    assert empty.argmin is None and empty.argmax is None
    assert empty.evidence == "0|0|1|empty_domain|empty_domain|empty_domain|empty_domain|"
    assert _cell(empty, "minimum").state == "unavailable"
    assert _cell(empty, "minimum").reason_code == "empty_domain"
    assert _cell(empty, "argmax").reason_code == "empty_domain"
    assert _cell(empty, "minimum") != _cell(zeros, "minimum")
    assert {item.output_id: item for item in empty.outputs}["indexed_values"].table.total_count == 0


def test_bounds_permutations_and_the_exact_power_of_one_hundred() -> None:
    wide = estimate_indexed_aggregation({"values": [100] * 8})
    assert wide.total == 800 and wide.product == _PRODUCT
    assert wide.product == 10000000000000000
    assert type(wide.product) is int
    assert wide.argmin == tuple(range(8)) and wide.argmax == tuple(range(8))
    negative = estimate_indexed_aggregation({"values": [-100] * 8})
    assert negative.total == -800 and negative.product == _PRODUCT
    ends = estimate_indexed_aggregation({"values": [-100, 100]})
    assert ends.total == 0 and ends.product == -10000
    assert ends.argmin == (0,) and ends.argmax == (1,)
    original = estimate_indexed_aggregation({"values": [2, -3, 5, 5]})
    permuted = estimate_indexed_aggregation({"values": [5, 2, -3, 5]})
    assert permuted.total == original.total and permuted.product == original.product
    assert permuted.argmin == (2,) and permuted.argmax == (0, 3)


def test_reentry_accepts_the_derived_count() -> None:
    experiment = next(
        item
        for item in load_catalog().discover()
        if item.experiment_id == AGGREGATION_EXPERIMENT_ID
    )
    resolved = resolve_indexed_aggregation(experiment, {"values": [2, -3, 5, 5]})
    assert resolve_indexed_aggregation(experiment, resolved) == resolved
    with pytest.raises(ContractViolation, match="value_count does not match"):
        resolve_indexed_aggregation(experiment, {"values": [2, -3, 5, 5], "value_count": 3})


def test_preflight_rejects_invalid_integers_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.finite_indexed_aggregation.evaluate_indexed_aggregation",
        rejected,
    )
    payloads = [
        {},
        {"values": [1], "note": "extra"},
        {"values": [True]},
        {"values": [1.0]},
        {"values": ["1"]},
        {"values": [1, 101]},
        {"values": [-101]},
        {"values": [100] * 9},
        {"values": None},
        {"values": 5},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_indexed_aggregation(payload)
    assert calls == []
