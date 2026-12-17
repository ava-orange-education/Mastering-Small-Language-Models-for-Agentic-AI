"""Independent fixtures for serial and critical-path latency budgets."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import latency_budget_critical_path as budget
from utm_lab.estimates.latency_budget_critical_path import (
    LatencyBudget,
    estimate_latency_budget,
)

_FORWARD = [
    ["a", "b"],
    ["a", "c"],
    ["a", "d"],
    ["b", "c"],
    ["b", "d"],
    ["c", "d"],
]


def _run(
    stage_ids: list[str],
    durations: list[int],
    edges: list[list[str]],
    queue_ms: int = 0,
    retry_ms: int = 0,
) -> LatencyBudget:
    return estimate_latency_budget(
        {
            "stage_ids": stage_ids,
            "durations": durations,
            "edges": edges,
            "queue_ms": queue_ms,
            "retry_ms": retry_ms,
        }
    )


def _path_holds(result: LatencyBudget) -> None:
    edges = set(result.edges)
    path = result.critical_path
    assert all((path[index], path[index + 1]) in edges for index in range(len(path) - 1))
    positions = {stage_id: index for index, stage_id in enumerate(result.stage_ids)}
    total = sum(result.durations[positions[stage_id]] for stage_id in path)
    assert total == result.critical_path_duration


def test_chain_and_diamond_match_the_declared_budgets() -> None:
    chain_ids = ["s1", "s2", "s3", "s4"]
    chain_durations = [15, 20, 100, 10]
    chain_edges = [["s1", "s2"], ["s2", "s3"], ["s3", "s4"]]
    chain = _run(chain_ids, chain_durations, chain_edges, 25, 30)
    assert list(chain.finish_times) == [15, 35, 135, 145]
    assert chain.stage_sum == 145
    assert list(chain.critical_path) == ["s1", "s2", "s3", "s4"]
    assert chain.critical_path_duration == 145
    assert chain.serial_total == 200
    assert chain.dag_total == 200
    assert chain_ids == ["s1", "s2", "s3", "s4"]
    assert chain_durations == [15, 20, 100, 10]
    assert chain_edges == [["s1", "s2"], ["s2", "s3"], ["s3", "s4"]]
    _path_holds(chain)
    diamond = _run(
        ["ingress", "branch40", "branch70", "join"],
        [10, 40, 70, 20],
        [
            ["ingress", "branch40"],
            ["ingress", "branch70"],
            ["branch40", "join"],
            ["branch70", "join"],
        ],
    )
    assert list(diamond.finish_times) == [10, 50, 80, 100]
    assert diamond.stage_sum == 140
    assert list(diamond.critical_path) == ["ingress", "branch70", "join"]
    assert diamond.critical_path_duration == 100
    assert diamond.serial_total == 140
    assert diamond.dag_total == 100
    _path_holds(diamond)


def test_components_zeros_and_declaration_ties() -> None:
    disconnected = _run(
        ["a", "b", "c", "d"],
        [1, 1, 10, 1],
        [["a", "b"], ["c", "d"]],
    )
    assert list(disconnected.finish_times) == [1, 2, 10, 11]
    assert list(disconnected.critical_path) == ["c", "d"]
    assert disconnected.stage_sum == 13
    assert disconnected.critical_path_duration == 11
    assert disconnected.serial_total == 13 and disconnected.dag_total == 11
    _path_holds(disconnected)
    independent = _run(["a", "b"], [4, 9], [])
    assert list(independent.finish_times) == [4, 9]
    assert list(independent.critical_path) == ["b"]
    assert independent.serial_total == 13 and independent.dag_total == 9
    _path_holds(independent)
    zeros = _run(["a", "b"], [0, 0], [["a", "b"]])
    assert list(zeros.finish_times) == [0, 0]
    assert list(zeros.critical_path) == ["a", "b"]
    assert zeros.critical_path_duration == 0
    assert zeros.serial_total == 0 and zeros.dag_total == 0
    _path_holds(zeros)
    tied_preds = _run(["a", "b", "c"], [5, 5, 1], [["b", "c"], ["a", "c"]])
    assert list(tied_preds.finish_times) == [5, 5, 6]
    assert list(tied_preds.critical_path) == ["a", "c"]
    assert tied_preds.predecessors[2] == "a"
    _path_holds(tied_preds)
    tied_terminals = _run(["a", "b"], [10, 10], [])
    assert list(tied_terminals.finish_times) == [10, 10]
    assert list(tied_terminals.critical_path) == ["a"]
    assert tied_terminals.critical_path_duration == 10
    _path_holds(tied_terminals)
    shared = _run(["s", "left", "right"], [0, 5, 5], [["s", "left"], ["s", "right"]])
    assert list(shared.finish_times) == [0, 5, 5]
    assert list(shared.critical_path) == ["s", "left"]
    _path_holds(shared)


def test_cycles_and_bounds_fail_before_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("evaluation ran")

    monkeypatch.setattr(budget, "evaluate_latency", _blocked)
    rejected = (
        {"stage_ids": [], "durations": [], "edges": [], "queue_ms": 0, "retry_ms": 0},
        {
            "stage_ids": ["a", "b", "c", "d", "e"],
            "durations": [1, 1, 1, 1, 1],
            "edges": [],
            "queue_ms": 0,
            "retry_ms": 0,
        },
        {"stage_ids": ["stage0001"], "durations": [0], "edges": [], "queue_ms": 0, "retry_ms": 0},
        {"stage_ids": [""], "durations": [0], "edges": [], "queue_ms": 0, "retry_ms": 0},
        {"stage_ids": ["a", "a"], "durations": [1, 1], "edges": [], "queue_ms": 0, "retry_ms": 0},
        {"stage_ids": ["a"], "durations": [101], "edges": [], "queue_ms": 0, "retry_ms": 0},
        {"stage_ids": ["a"], "durations": [-1], "edges": [], "queue_ms": 0, "retry_ms": 0},
        {"stage_ids": ["a"], "durations": [True], "edges": [], "queue_ms": 0, "retry_ms": 0},
        {"stage_ids": ["a"], "durations": [1.0], "edges": [], "queue_ms": 0, "retry_ms": 0},
        {"stage_ids": ["a"], "durations": ["1"], "edges": [], "queue_ms": 0, "retry_ms": 0},
        {
            "stage_ids": ["a", "b", "c", "d"],
            "durations": [41, 40, 40, 40],
            "edges": [],
            "queue_ms": 0,
            "retry_ms": 0,
        },
        {
            "stage_ids": ["a", "b", "c", "d"],
            "durations": [1, 1, 1, 1],
            "edges": [["a", "b"]] * 7,
            "queue_ms": 0,
            "retry_ms": 0,
        },
        {
            "stage_ids": ["a", "b", "c", "d"],
            "durations": [100, 30, 10, 10],
            "edges": _FORWARD,
            "queue_ms": 0,
            "retry_ms": 0,
        },
        {"stage_ids": ["s1"], "durations": [1], "edges": [["s1"]], "queue_ms": 0, "retry_ms": 0},
        {
            "stage_ids": ["s1"],
            "durations": [1],
            "edges": [["s1", "s1", "s1"]],
            "queue_ms": 0,
            "retry_ms": 0,
        },
        {"stage_ids": ["s1"], "durations": [1], "edges": "s1", "queue_ms": 0, "retry_ms": 0},
        {"stage_ids": ["s1", "s2"], "durations": [1, 1], "edges": [[1, 2]], "queue_ms": 0, "retry_ms": 0},
        {
            "stage_ids": ["s1", "s2"],
            "durations": [1, 1],
            "edges": [["s1", "s2"], ["s1", "s2"]],
            "queue_ms": 0,
            "retry_ms": 0,
        },
        {"stage_ids": ["s1"], "durations": [1], "edges": [["s1", "missing"]], "queue_ms": 0, "retry_ms": 0},
        {"stage_ids": ["s1"], "durations": [1], "edges": [["s1", "s1"]], "queue_ms": 0, "retry_ms": 0},
        {"stage_ids": ["a"], "durations": [1], "edges": [], "queue_ms": -1, "retry_ms": 0},
        {"stage_ids": ["a"], "durations": [1], "edges": [], "queue_ms": 33, "retry_ms": 0},
        {"stage_ids": ["a"], "durations": [1], "edges": [], "queue_ms": True, "retry_ms": 0},
        {"stage_ids": ["a"], "durations": [1], "edges": [], "queue_ms": 0, "retry_ms": 33},
        {"stage_ids": ["a"], "durations": [1, 2], "edges": [], "queue_ms": 0, "retry_ms": 0},
        {
            "stage_ids": ["ready", "a", "b"],
            "durations": [5, 1, 1],
            "edges": [["a", "b"], ["b", "a"]],
            "queue_ms": 0,
            "retry_ms": 0,
        },
        {"stage_ids": ["a"], "durations": [1], "edges": [], "queue_ms": 0, "retry_ms": 0, "extra": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_latency_budget(values)
    assert calls == []
    monkeypatch.undo()
    accepted = _run(["a", "b", "c", "d"], [40, 40, 40, 40], [])
    assert accepted.stage_sum == 160 and list(accepted.critical_path) == ["a"]
    bounded = _run(["a", "b", "c", "d"], [100, 20, 10, 10], _FORWARD)
    assert bounded.stage_sum == 140 and bounded.critical_path_duration == 140
    _path_holds(bounded)
    endpoint = _run(["stage001"], [100], [], 0, 32)
    assert endpoint.serial_total == 132 and endpoint.dag_total == 132
    serial_ids = ["stage001", "stage002", "stage003", "ddd"]
    serial = _run(serial_ids, [10, 10, 10, 5], [["stage001", "stage002"], ["stage002", "stage003"]])
    assert list(serial.critical_path) == ["stage001", "stage002", "stage003"]
    _path_holds(serial)
    with pytest.raises(ContractViolation):
        _run(
            ["stage001", "stage002", "stage003", "dddd"],
            [10, 10, 10, 5],
            [["stage001", "stage002"], ["stage002", "stage003"]],
        )
