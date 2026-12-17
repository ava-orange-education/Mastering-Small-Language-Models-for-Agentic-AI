"""Dependency gating, declaration-order ties, and whole-graph preflight."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.dependency_gated_tasks import (
    _descriptor as descriptor,
)
from utm_lab.estimates.dependency_gated_tasks import (
    estimate_dependency_gated_tasks as estimate,
)
from utm_lab.estimates.dependency_gated_tasks import (
    resolve_dependency_gated_tasks as resolve,
)

_IDS = [30, 10, 20, 40, 50]
_EDGES = [[10, 30], [20, 30], [30, 40]]
_OUTCOMES = [True, True, False, True, True]


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "task_ids": list(_IDS),
        "edges": [list(edge) for edge in _EDGES],
        "outcomes": list(_OUTCOMES),
    }
    payload.update(overrides)
    return payload


def test_fixture_blocks_dependents_and_continues_the_independent_task(monkeypatch) -> None:
    seen: list[bool] = []

    def spy(outcome: bool) -> bool:
        seen.append(outcome)
        return outcome

    monkeypatch.setattr("utm_lab.estimates.dependency_gated_tasks.execute_mock", spy)
    result = estimate(_request())
    assert result.visit_order == (10, 20, 30, 40, 50)
    assert result.dispatch_order == (10, 20, 50)
    assert seen == [True, False, True]
    assert result.mock_invocations == 3
    assert len(set(result.dispatch_order)) == len(result.dispatch_order)
    assert [state.status for state in result.states] == [
        "blocked",
        "verified",
        "failed",
        "blocked",
        "verified",
    ]
    by_id = {state.task_id: state for state in result.states}
    assert by_id[30].blocking_parents == (20,)
    assert by_id[40].blocking_parents == (30,)
    assert by_id[10].blocking_parents == ()
    assert result.task_count == 5
    assert result.dispatch_count == 3
    assert result.verified_count == 2
    assert result.failed_count == 1
    assert result.blocked_count == 2
    assert result.all_verified is False


def test_all_true_variant_verifies_every_task(monkeypatch) -> None:
    seen: list[bool] = []

    def spy(outcome: bool) -> bool:
        seen.append(outcome)
        return outcome

    monkeypatch.setattr("utm_lab.estimates.dependency_gated_tasks.execute_mock", spy)
    result = estimate(_request(outcomes=[True, True, True, True, True]))
    assert result.visit_order == (10, 20, 30, 40, 50)
    assert result.dispatch_order == (10, 20, 30, 40, 50)
    assert seen == [True, True, True, True, True]
    assert result.verified_count == 5
    assert result.failed_count == 0
    assert result.blocked_count == 0
    assert result.all_verified is True
    assert all(state.blocking_parents == () for state in result.states)


def test_branches_ties_and_multiple_blocking_parents(monkeypatch) -> None:
    calls = {"count": 0}

    def spy(outcome: bool) -> bool:
        calls["count"] += 1
        return outcome

    monkeypatch.setattr("utm_lab.estimates.dependency_gated_tasks.execute_mock", spy)
    tie = estimate(
        _request(task_ids=[30, 10, 50], edges=[[10, 30]], outcomes=[True, True, True])
    )
    assert tie.visit_order == (10, 30, 50)
    assert tie.dispatch_order == (10, 30, 50)
    disconnected = estimate(
        _request(task_ids=[20, 10], edges=[], outcomes=[False, True])
    )
    assert disconnected.visit_order == (20, 10)
    assert disconnected.dispatch_order == (20, 10)
    assert [state.status for state in disconnected.states] == ["failed", "verified"]
    direct = estimate(
        _request(
            task_ids=[30, 10, 20],
            edges=[[20, 30], [10, 30]],
            outcomes=[True, False, False],
        )
    )
    assert direct.dispatch_order == (10, 20)
    assert direct.states[0].blocking_parents == (10, 20)
    inherited = estimate(
        _request(
            task_ids=[40, 10, 20, 30],
            edges=[[10, 20], [10, 30], [20, 40], [30, 40]],
            outcomes=[True, False, True, True],
        )
    )
    by_id = {state.task_id: state for state in inherited.states}
    assert inherited.dispatch_order == (10,)
    assert by_id[20].blocking_parents == (10,)
    assert by_id[30].blocking_parents == (10,)
    assert by_id[40].blocking_parents == (20, 30)
    assert calls["count"] == tie.dispatch_count + disconnected.dispatch_count + 2 + 1


def test_cycle_and_valid_resolution_do_not_dispatch(monkeypatch) -> None:
    def fail(outcome: bool) -> bool:
        raise AssertionError(outcome)

    monkeypatch.setattr("utm_lab.estimates.dependency_gated_tasks.execute_mock", fail)
    experiment = descriptor()
    with pytest.raises(ContractViolation, match="graph contains a cycle"):
        resolve(
            experiment,
            _request(
                task_ids=[30, 10, 20],
                edges=[[10, 20], [20, 10]],
                outcomes=[True, True, True],
            ),
        )
    admitted = resolve(experiment, _request())
    assert admitted["task_ids"] == (30, 10, 20, 40, 50)
    assert admitted["task_count"] == 5


def test_requests_stay_immutable_across_independent_runs() -> None:
    payload = _request()
    first = estimate(payload)
    payload["outcomes"][1] = False
    payload["task_ids"].append(99)
    second = estimate(_request())
    assert first == second
    assert first.dispatch_order == (10, 20, 50)


def test_invalid_graphs_and_resource_boundaries() -> None:
    experiment = descriptor()
    six = estimate(
        _request(
            task_ids=[1, 2, 3, 4, 5, 6],
            edges=[],
            outcomes=[True, True, True, True, True, True],
        )
    )
    assert six.task_count == 6 and six.all_verified is True
    chain = estimate(
        _request(
            task_ids=[1, 2, 3, 4, 5],
            edges=[[1, 2], [2, 3], [3, 4], [4, 5]],
            outcomes=[True, True, True, True, True],
        )
    )
    assert chain.dispatch_order == (1, 2, 3, 4, 5)
    lone = estimate(_request(task_ids=[60], edges=[], outcomes=[True]))
    assert lone.visit_order == (60,)
    rejected = {
        "task count exceeds the declared bound": _request(
            task_ids=[1, 2, 3, 4, 5, 6, 7],
            edges=[],
            outcomes=[True, True, True, True, True, True, True],
        ),
        "edge count exceeds the declared bound": _request(
            task_ids=[1, 2, 3, 4, 5],
            edges=[[1, 2], [2, 3], [3, 4], [4, 5], [1, 3]],
            outcomes=[True, True, True, True, True],
        ),
        "task id exceeds the declared bound": _request(
            task_ids=[61],
            edges=[],
            outcomes=[True],
        ),
        "graph work exceeds the declared bound": _request(
            task_ids=[1, 2, 3, 4, 5, 6],
            edges=[[1, 2], [2, 3], [3, 4], [4, 5]],
            outcomes=[True, True, True, True, True, True],
        ),
        "serialized task output exceeds the declared bound": _request(
            task_ids=[1, 2, 3, 4, 5, 6],
            edges=[[1, 2], [2, 3]],
            outcomes=[True, True, True, True, True, True],
        ),
        "trace size exceeds the declared bound": _request(
            task_ids=[1, 2, 3, 4, 5, 6],
            edges=[[1, 2]],
            outcomes=[True, True, True, True, True, True],
        ),
        "task ids must be unique": _request(task_ids=[10, 10], edges=[], outcomes=[True, True]),
        "edges must be unique": _request(
            task_ids=[10, 30],
            edges=[[10, 30], [10, 30]],
            outcomes=[True, True],
        ),
        "edges reject a self-edge": _request(task_ids=[10], edges=[[10, 10]], outcomes=[True]),
        "edge endpoint is unknown": _request(task_ids=[10], edges=[[10, 7]], outcomes=[True]),
        "edges must contain parent and child": _request(
            task_ids=[10, 30],
            edges=[[10]],
            outcomes=[True, True],
        ),
        "outcomes are not aligned with tasks": _request(outcomes=[True, True]),
        "outcomes must be bools": _request(outcomes=[True, True, 1, True, True]),
        "task id requires an int": _request(
            task_ids=[True],
            edges=[],
            outcomes=[True],
        ),
        "task id rejects a negative value": _request(task_ids=[-1], edges=[], outcomes=[True]),
        "outcomes requires a list": _request(outcomes=True),
        "task ids must be a nonempty sequence": _request(task_ids=[], edges=[], outcomes=[]),
        "request contains an unknown parameter": _request(extra=1),
    }
    with pytest.raises(ContractViolation, match="task id exceeds the declared bound"):
        resolve(experiment, _request(task_ids=[10**400], edges=[], outcomes=[True]))
    with pytest.raises(ContractViolation, match="task id requires an int"):
        resolve(experiment, _request(task_ids=[10.0], edges=[], outcomes=[True]))
    with pytest.raises(ContractViolation, match="edge endpoint requires an int"):
        resolve(
            experiment,
            _request(task_ids=[10, 30], edges=[[10.0, 30]], outcomes=[True, True]),
        )
    for message, payload in rejected.items():
        with pytest.raises(ContractViolation, match=message):
            resolve(experiment, payload)
