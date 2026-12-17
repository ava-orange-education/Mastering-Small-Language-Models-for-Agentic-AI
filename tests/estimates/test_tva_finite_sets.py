"""Finite set operations, universe order, and exact cardinalities."""

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import SETS_EXPERIMENT_ID
from utm_lab.estimates.finite_set_operations import (
    estimate_finite_sets,
    resolve_finite_sets,
)

_REFERENCE = (
    "5|3|3|5|1|2|2|2|2|9|1,2,3,4,5|3|1,2|4,5|4,5|1,2|"
    "1,3;1,4;1,5;2,3;2,4;2,5;3,3;3,4;3,5|0|0|0|0|0"
)
_PAIRS = (
    (1, 3),
    (1, 4),
    (1, 5),
    (2, 3),
    (2, 4),
    (2, 5),
    (3, 3),
    (3, 4),
    (3, 5),
)


def _sets(universe, left, right):
    return {"universe_values": universe, "left_values": left, "right_values": right}


def _values(result, output_id):
    table = {item.output_id: item for item in result.outputs}[output_id].table
    return [row[0].value for row in table.rows]


def test_reference_sets_follow_universe_order_and_exact_counts() -> None:
    result = estimate_finite_sets(_sets([1, 2, 3, 4, 5], [1, 2, 3], [3, 4, 5]))
    assert result.union_values == (1, 2, 3, 4, 5)
    assert result.intersection_values == (3,)
    assert result.left_minus_right == (1, 2)
    assert result.right_minus_left == (4, 5)
    assert result.left_complement == (4, 5)
    assert result.right_complement == (1, 2)
    assert result.product_pairs == _PAIRS
    assert len(result.union_values) == 3 + 3 - 1
    assert len(result.product_pairs) == 3 * 3
    assert result.cardinality_identity == 1
    assert result.evidence == _REFERENCE
    assert _values(result, "union") == [1, 2, 3, 4, 5]
    assert _values(result, "intersection") == [3]


def test_permutations_and_an_extra_universe_element_keep_universe_order() -> None:
    permuted = estimate_finite_sets(_sets([1, 2, 3, 4, 5], [3, 1, 2], [5, 3, 4]))
    assert permuted.evidence == _REFERENCE
    ordered = estimate_finite_sets(_sets([1, 9, 2, 3, 4, 5], [3, 1, 2], [5, 4, 3]))
    assert ordered.union_values == (1, 2, 3, 4, 5)
    assert ordered.intersection_values == (3,)
    assert ordered.left_minus_right == (1, 2)
    assert ordered.right_minus_left == (4, 5)
    assert ordered.left_complement == (9, 4, 5)
    assert ordered.right_complement == (1, 9, 2)
    assert ordered.product_pairs == _PAIRS
    assert len(ordered.union_values) == 3 + 3 - 1


def test_relations_cover_equality_proper_subset_and_disjoint_operands() -> None:
    equal = estimate_finite_sets(_sets([1, 2, 3], [2, 1], [1, 2]))
    assert (equal.left_subset_of_right, equal.right_subset_of_left, equal.sets_equal) == (1, 1, 1)
    assert equal.left_proper_subset_of_right == 0 and equal.right_proper_subset_of_left == 0
    assert equal.union_values == (1, 2) and equal.intersection_values == (1, 2)
    assert equal.product_pairs == ((1, 1), (1, 2), (2, 1), (2, 2))
    assert len(equal.union_values) == 2 + 2 - 2

    proper = estimate_finite_sets(_sets([1, 2], [1], [2, 1]))
    assert proper.left_subset_of_right == 1 and proper.left_proper_subset_of_right == 1
    assert proper.right_subset_of_left == 0 and proper.sets_equal == 0
    assert proper.right_minus_left == (2,) and proper.product_pairs == ((1, 1), (1, 2))

    disjoint = estimate_finite_sets(_sets([1, 2], [1], [2]))
    assert disjoint.intersection_values == ()
    assert disjoint.union_values == (1, 2)
    assert disjoint.product_pairs == ((1, 2),)
    assert len(disjoint.union_values) == 1 + 1 - 0
    assert {item.output_id: item for item in disjoint.outputs}["intersection"].table.total_count == 0


def test_empty_operands_and_the_empty_universe_stay_present() -> None:
    empty_left = estimate_finite_sets(_sets([1, 2], [], [2, 1]))
    assert empty_left.union_values == (1, 2)
    assert empty_left.left_values == () and empty_left.product_pairs == ()
    assert empty_left.left_subset_of_right == 1 and empty_left.left_proper_subset_of_right == 1
    assert empty_left.sets_equal == 0
    assert len(empty_left.union_values) == 0 + 2 - 0
    empty = estimate_finite_sets(_sets([], [], []))
    assert empty.union_values == () and empty.product_pairs == ()
    assert empty.left_complement == () and empty.right_complement == ()
    assert (empty.left_subset_of_right, empty.right_subset_of_left, empty.sets_equal) == (1, 1, 1)
    assert empty.left_proper_subset_of_right == 0 and empty.right_proper_subset_of_left == 0
    assert empty.cardinality_identity == 1
    assert empty.evidence == "0|0|0|0|0|0|0|0|0|0||||||||1|1|0|0|1"
    tables = {item.output_id: item.table for item in empty.outputs}
    assert tables["union"].total_count == 0 and tables["product"].total_count == 0
    assert tables["union"].rows == () and tables["product"].rows == ()


def test_eight_by_eight_product_uses_exact_cardinality() -> None:
    universe = [-100, -1, 0, 1, 2, 3, 4, 100]
    result = estimate_finite_sets(_sets(universe, list(reversed(universe)), universe))
    assert result.left_values == tuple(universe)
    assert result.product_pairs[0] == (-100, -100)
    assert result.product_pairs[-1] == (100, 100)
    assert len(result.product_pairs) == 64
    assert len(result.union_values) == 8 + 8 - 8
    assert result.sets_equal == 1 and result.cardinality_identity == 1
    assert {item.output_id: item for item in result.outputs}["product"].table.total_count == 64


def test_reentry_accepts_the_resolved_counts() -> None:
    experiment = next(
        item for item in load_catalog().discover() if item.experiment_id == SETS_EXPERIMENT_ID
    )
    supplied = _sets([1, 2, 3, 4, 5], [3, 1, 2], [5, 3, 4])
    resolved = resolve_finite_sets(experiment, supplied)
    assert resolve_finite_sets(experiment, resolved) == resolved
    with pytest.raises(ContractViolation, match="left_count does not match"):
        resolve_finite_sets(experiment, {**supplied, "left_count": 2})


def test_preflight_rejects_every_bad_member_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.finite_set_operations.evaluate_finite_sets",
        rejected,
    )
    universe = [1, 2, 3, 4, 5]
    payloads = [
        {"left_values": [1], "right_values": [1]},
        _sets([1, 1], [1], [1]),
        _sets(universe, [1, 1], [1]),
        _sets(universe, [1], [5, 5]),
        _sets(universe, [1, 6], [1]),
        _sets(universe + [6, 7, 8, 9], [], []),
        _sets(universe, [True], []),
        _sets(universe, [1.0], []),
        _sets(universe, ["1"], []),
        _sets(universe, [1, 101], []),
        _sets(universe, [-101], []),
        _sets([101], [], []),
        {**_sets(universe, [1], [1]), "note": "extra"},
        _sets(None, [], []),
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_finite_sets(payload)
    assert calls == []
