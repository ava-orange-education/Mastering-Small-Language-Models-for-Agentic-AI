"""Independent fixtures for synthetic registry lineage."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import registry_lineage as lineage
from utm_lab.estimates.registry_lineage import estimate_registry_lineage

_ORDER = ("base", "alternate", "adapter", "build")
_PARENTS = ("adapter", "alternate")
_ANCESTORS = ("base", "alternate", "adapter")


def test_declared_build_lineage_is_stable_and_shares_base_once() -> None:
    primary = estimate_registry_lineage(_primary())
    assert primary.order == _ORDER
    assert primary.direct_parents == _PARENTS
    assert primary.ancestors == _ANCESTORS
    assert primary.ancestors.count("base") == 1
    assert primary.artifact_count == 4
    assert primary.edge_count == 4
    assert primary.ancestor_count == 3
    assert primary.evidence == "base,alternate,adapter,build|adapter,alternate|base,alternate,adapter"


def test_roots_stay_visible_and_an_unrelated_cycle_rejects_the_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = estimate_registry_lineage({**_primary(), "target_id": "base"})
    assert root.order == _ORDER
    assert root.direct_parents == ()
    assert root.ancestors == ()
    assert root.ancestor_count == 0
    side = estimate_registry_lineage(_side())
    assert side.order == ("side", "base", "alternate", "adapter", "build")
    assert side.ancestors == _ANCESTORS
    assert "side" not in side.ancestors
    assert side.artifact_count == 5
    assert side.edge_count == 4
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("lineage ran")

    monkeypatch.setattr(lineage, "evaluate_registry_lineage", _blocked)
    cycled = _primary()
    cycled["artifacts"] = [
        *cycled["artifacts"],
        ["left", "right"],
        ["right", "left"],
    ]
    with pytest.raises(ContractViolation, match="cycle"):
        estimate_registry_lineage(cycled)
    assert calls == []


def test_malformed_references_and_bounds_fail_before_lineage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("lineage ran")

    monkeypatch.setattr(lineage, "evaluate_registry_lineage", _blocked)
    rejected = (
        _rows([["build", "adapter"], ["build"]]),
        _rows([["build", "base", "base"], ["base"]]),
        _rows([["build", "missing"], ["base"]]),
        {**_primary(), "target_id": "other"},
        _rows([["build", "build"]]),
        _rows([]),
        {**_primary(), "note": 1},
        _rows([["build", 1], ["base"]]),
        {**_primary(), "target_id": None},
        _rows([["build/1"]]),
        _rows([["a" * 17]]),
        _rows(
            [
                ["child", "p1", "p2", "p3", "p4", "p5"],
                ["p1"],
                ["p2"],
                ["p3"],
                ["p4"],
                ["p5"],
            ]
        ),
        _nine_edges(),
        _rows([[name] for name in "abcdefghi"]),
        _long_chain(),
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_registry_lineage(values)
    assert calls == []


def test_inclusive_bounds_are_admitted() -> None:
    four_parents = estimate_registry_lineage(
        _rows(
            [
                ["p1"],
                ["p2"],
                ["p3"],
                ["p4"],
                ["child", "p1", "p2", "p3", "p4"],
            ],
            "child",
        )
    )
    assert four_parents.direct_parents == ("p1", "p2", "p3", "p4")
    assert four_parents.edge_count == 4
    wide = estimate_registry_lineage(_eight_edges())
    assert wide.artifact_count == 8
    assert wide.edge_count == 8
    assert wide.order == tuple("abcdefgh")
    long_id = "a" * 16
    named = estimate_registry_lineage(_rows([[long_id]], long_id))
    assert named.order == (long_id,)
    assert named.edge_count == 0
    dotted = estimate_registry_lineage(_rows([["a.b_c-1"]], "a.b_c-1"))
    assert dotted.order == ("a.b_c-1",)


def _primary() -> dict[str, object]:
    return _rows(
        [
            ["build", "adapter", "alternate"],
            ["alternate", "base"],
            ["adapter", "base"],
            ["base"],
        ],
        "build",
    )


def _side() -> dict[str, object]:
    return _rows(
        [
            ["side"],
            ["build", "adapter", "alternate"],
            ["alternate", "base"],
            ["adapter", "base"],
            ["base"],
        ],
        "build",
    )


def _rows(artifacts: list[list[object]], target_id: str = "build") -> dict[str, object]:
    return {"artifacts": artifacts, "target_id": target_id}


def _eight_edges() -> dict[str, object]:
    return _rows(
        [
            ["a"],
            ["b", "a"],
            ["c", "a"],
            ["d", "a"],
            ["e", "a"],
            ["f", "b"],
            ["g", "b"],
            ["h", "b", "c"],
        ],
        "h",
    )


def _nine_edges() -> dict[str, object]:
    values = _eight_edges()
    artifacts = values["artifacts"]
    assert isinstance(artifacts, list)
    artifacts[6] = ["g", "b", "a"]
    return values


def _long_chain() -> dict[str, object]:
    names = [letter + ("x" * 15) for letter in "abcdefgh"]
    rows = [[names[0]]]
    rows.extend([name, names[index]] for index, name in enumerate(names[1:]))
    return _rows(rows, names[-1])
