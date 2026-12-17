"""Finite relation classification, including empty and absent inverses."""

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import MAPPING_EXPERIMENT_ID
from utm_lab.estimates.finite_mapping_properties import (
    estimate_finite_mapping,
    resolve_finite_mapping,
)

_REFERENCE = (
    "2|2|2|1|1|1|1|1|1|x,a;y,b|a:1;b:1|x:1;y:1|x,y|a,x;b,y"
)
_PAIRS = (
    {"domain_id": "a", "codomain_id": "x"},
    {"domain_id": "b", "codomain_id": "y"},
    {"domain_id": "b", "codomain_id": "y"},
)


def _relation(domain, codomain, pairs):
    return {"domain_ids": domain, "codomain_ids": codomain, "pairs": pairs}


def _pair(domain_id, codomain_id):
    return {"domain_id": domain_id, "codomain_id": codomain_id}


def _cell(result, output_id):
    table = {item.output_id: item for item in result.outputs}[output_id].table
    return table.rows[0][0]


def _counts(result, output_id):
    table = {item.output_id: item for item in result.outputs}[output_id].table
    return [row[0].value for row in table.rows]


def test_reference_bijection_deduplicates_and_inverts_in_codomain_order() -> None:
    result = estimate_finite_mapping(_relation(["a", "b"], ["x", "y"], _PAIRS))
    assert result.pairs == (("a", "x"), ("b", "y"))
    assert result.outgoing == (1, 1)
    assert result.incoming == (1, 1)
    assert result.image_ids == ("x", "y")
    assert (result.is_total, result.is_single_valued, result.is_function) == (1, 1, 1)
    assert (result.injective, result.surjective, result.bijective) == (1, 1, 1)
    assert result.inverse_pairs == (("x", "a"), ("y", "b"))
    assert result.round_trip == 1
    assert result.evidence == _REFERENCE
    assert _counts(result, "outgoing") == [1, 1]
    assert _counts(result, "incoming") == [1, 1]
    assert _counts(result, "image") == [1, 1]
    assert _cell(result, "inverse_count").state == "finite"
    assert _cell(result, "inverse_count").value == 2


def test_function_properties_cover_the_declared_edge_relations() -> None:
    injection = estimate_finite_mapping(_relation(["a"], ["x", "y"], [_pair("a", "x")]))
    assert (injection.injective, injection.surjective, injection.bijective) == (1, 0, 0)
    assert injection.image_ids == ("x",)
    assert injection.incoming == (1, 0)
    assert injection.inverse_pairs is None
    assert injection.evidence == "1|2|1|1|1|1|1|0|0|absent|a:1|x:1;y:0|x|a,x"

    collision = estimate_finite_mapping(
        _relation(["a", "b"], ["x"], [_pair("a", "x"), _pair("b", "x")])
    )
    assert (collision.injective, collision.surjective, collision.bijective) == (0, 1, 0)
    assert collision.incoming == (2,)
    assert collision.inverse_pairs is None
    assert collision.evidence == "2|1|2|1|1|1|0|1|0|absent|a:1;b:1|x:2|x|a,x;b,x"

    missing = estimate_finite_mapping(_relation(["a", "b"], ["x"], [_pair("a", "x")]))
    assert (missing.is_total, missing.is_single_valued, missing.is_function) == (0, 1, 0)
    assert missing.injective is None and missing.surjective is None and missing.bijective is None
    assert _cell(missing, "injective").reason_code == "not_a_function"
    assert missing.evidence == "2|1|1|0|1|0|not_a_function|absent|a:1;b:0|x:1|x|a,x"

    split = estimate_finite_mapping(
        _relation(["a"], ["x", "y"], [_pair("a", "x"), _pair("a", "y")])
    )
    assert (split.is_total, split.is_single_valued, split.is_function) == (1, 0, 0)
    assert split.outgoing == (2,)
    assert split.inverse_pairs is None
    assert split.evidence == "1|2|2|1|0|0|not_a_function|absent|a:2|x:1;y:1|x,y|a,x;a,y"


def test_empty_inverse_stays_distinct_from_an_absent_inverse() -> None:
    empty = estimate_finite_mapping(_relation([], [], []))
    unused = estimate_finite_mapping(_relation([], ["x"], []))
    blocked = estimate_finite_mapping(_relation(["a"], [], []))
    assert empty.inverse_pairs == ()
    assert empty.is_function == 1 and empty.bijective == 1 and empty.round_trip == 1
    assert empty.evidence == "0|0|0|1|1|1|1|1|1|empty||||"
    assert _cell(empty, "inverse_count").state == "finite"
    assert _cell(empty, "inverse_count").value == 0
    assert {item.output_id: item for item in empty.outputs}["image"].table.total_count == 0
    assert unused.inverse_pairs is None
    assert (unused.injective, unused.surjective, unused.bijective) == (1, 0, 0)
    assert unused.evidence == "0|1|0|1|1|1|1|0|0|absent||x:0||"
    assert blocked.is_function == 0 and blocked.inverse_pairs is None
    assert blocked.evidence == "1|0|0|0|1|0|not_a_function|absent|a:0|||"
    assert _cell(empty, "inverse_count") != _cell(blocked, "inverse_count")
    assert _cell(blocked, "inverse_count").state == "unavailable"
    assert _cell(blocked, "inverse_count").reason_code == "not_a_bijection"


def test_image_and_counts_follow_declaration_order() -> None:
    result = estimate_finite_mapping(
        _relation(["b", "a"], ["y", "x"], [_pair("a", "x"), _pair("b", "y")])
    )
    assert result.outgoing == (1, 1)
    assert result.incoming == (1, 1)
    assert result.image_ids == ("y", "x")
    assert result.inverse_pairs == (("y", "b"), ("x", "a"))
    assert result.pairs == (("a", "x"), ("b", "y"))


def test_overlap_and_case_sensitive_endpoints_are_distinct() -> None:
    loop = estimate_finite_mapping(_relation(["a"], ["a"], [_pair("a", "a")]))
    assert loop.bijective == 1 and loop.inverse_pairs == (("a", "a"),)
    split = estimate_finite_mapping(
        _relation(["A", "a"], ["x"], [_pair("A", "x"), _pair("a", "x")])
    )
    assert split.pairs == (("A", "x"), ("a", "x"))
    assert split.is_function == 1 and split.injective == 0 and split.inverse_pairs is None


def test_exact_bounds_and_reentry_keep_the_distinct_count() -> None:
    domain = [f"d{index}" for index in range(8)]
    codomain = [f"c{index}" for index in range(8)]
    pairs = [_pair(domain[index], codomain[index]) for index in range(8)]
    pairs.extend(pairs[:8])
    wide = f"{'n' * 16}"
    result = estimate_finite_mapping(
        _relation([*"ab", wide], [*"xy", "z"], [_pair("a", "x"), _pair(wide, "z"), _pair("b", "y")])
    )
    assert result.is_function == 1 and len(wide) == 16
    bounded = estimate_finite_mapping(_relation(domain, codomain, pairs))
    assert bounded.domain_ids == tuple(domain)
    assert len(bounded.pairs) == 8
    assert bounded.bijective == 1
    experiment = next(
        item for item in load_catalog().discover() if item.experiment_id == MAPPING_EXPERIMENT_ID
    )
    resolved = resolve_finite_mapping(experiment, _relation(["a", "b"], ["x", "y"], _PAIRS))
    assert resolve_finite_mapping(experiment, resolved) == resolved
    assert resolved["pair_count"] == 2
    with pytest.raises(ContractViolation, match="pair_count does not match"):
        resolve_finite_mapping(
            experiment,
            {**_relation(["a", "b"], ["x", "y"], _PAIRS), "pair_count": 3},
        )


def test_preflight_rejects_every_bad_row_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.finite_mapping_properties.evaluate_finite_mapping",
        rejected,
    )
    valid = _pair("a", "x")
    later = {"domain_id": "missing", "codomain_id": "x"}
    payloads = [
        {"codomain_ids": ["x"], "pairs": []},
        _relation(["a", "a"], ["x"], []),
        _relation(["a"], ["x", "x"], []),
        _relation(["a.b"], ["x"], []),
        _relation([""], ["x"], []),
        _relation(["n" * 17], ["x"], []),
        _relation([True], ["x"], []),
        _relation(["a"], ["x"], [valid, later]),
        _relation(["a"], ["x"], [_pair("a", "missing")]),
        _relation(["a"], ["x"], [{"domain_id": "a", "codomain_id": "x", "note": "extra"}]),
        _relation(["a"], ["x"], [{"domain_id": "a"}]),
        _relation(["a"], ["x"], ["a,x"]),
        _relation([f"d{index}" for index in range(9)], ["x"], []),
        _relation(["a"], [f"c{index}" for index in range(9)], []),
        _relation(["a"], ["x"], [_pair("a", "x") for _ in range(17)]),
        {**_relation(["a"], ["x"], []), "note": "extra"},
        _relation(None, ["x"], []),
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_finite_mapping(payload)
    assert calls == []
