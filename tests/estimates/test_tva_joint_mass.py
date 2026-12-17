"""Supplied joint masses, with exact marginals and conditionals."""

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import JOINT_EXPERIMENT_ID
from utm_lab.estimates.joint_marginal_and_conditional_mass import (
    estimate_joint_mass,
    resolve_joint_mass,
)

_X = [11, 3, 7, 5]
_Y = [4, 9, 2]
_JOINT = [[1500, 500, 0], [1000, 2500, 0], [0, 0, 0], [500, 1000, 3000]]
_EVIDENCE = (
    "11,4:1500;11,9:500;11,2:0;3,4:1000;3,9:2500;3,2:0;"
    "7,4:0;7,9:0;7,2:0;5,4:500;5,9:1000;5,2:3000|"
    "11:2000;3:3500;7:0;5:4500|4:3000;9:4000;2:3000|"
    "11:3/4,1/4,0/1;3:2/7,5/7,0/1;7:zero_x_marginal;5:1/9,2/9,2/3"
)


def _request(x_ids=None, y_ids=None, joint=None):
    return {
        "x_ids": _X if x_ids is None else x_ids,
        "y_ids": _Y if y_ids is None else y_ids,
        "joint_masses_bps": _JOINT if joint is None else joint,
    }


def test_v15_joint_keeps_reduced_conditionals_and_a_zero_row() -> None:
    x_ids = [row for row in _X]
    y_ids = [row for row in _Y]
    joint = [list(row) for row in _JOINT]
    result = estimate_joint_mass(_request(x_ids, y_ids, joint))
    assert x_ids == _X and y_ids == _Y and joint == _JOINT
    assert result.x_ids == (11, 3, 7, 5)
    assert result.y_ids == (4, 9, 2)
    assert result.x_marginals_bps == (2000, 3500, 0, 4500)
    assert result.y_marginals_bps == (3000, 4000, 3000)
    assert result.conditional_rows[0] == ((3, 4), (1, 4), (0, 1))
    assert result.conditional_rows[1] == ((2, 7), (5, 7), (0, 1))
    assert result.conditional_rows[2] is None
    assert result.conditional_rows[3] == ((1, 9), (2, 9), (2, 3))
    assert sum(result.x_marginals_bps) == 10000
    assert sum(result.y_marginals_bps) == 10000
    assert result.evidence == _EVIDENCE
    status = {item.output_id: item for item in result.outputs}["conditional_rows"].table
    assert status.rows[2][2].state == "unavailable"
    assert status.rows[2][2].reason_code == "zero_x_marginal"
    assert status.rows[2][2].value is None


def test_singleton_zero_column_permutation_and_exact_limit() -> None:
    single = estimate_joint_mass(_request([11], [4], [[10000]]))
    assert single.x_marginals_bps == (10000,)
    assert single.y_marginals_bps == (10000,)
    assert single.conditional_rows == (((1, 1),),)
    shared = [4, 9]
    shared_y = [4, 2]
    shared_joint = [[6000, 0], [4000, 0]]
    zero_column = estimate_joint_mass(_request(shared, shared_y, shared_joint))
    assert shared == [4, 9] and shared_y == [4, 2] and shared_joint == [[6000, 0], [4000, 0]]
    assert zero_column.y_marginals_bps == (10000, 0)
    assert zero_column.conditional_rows == (((1, 1), (0, 1)), ((1, 1), (0, 1)))
    order_x = (3, 0, 2, 1)
    order_y = (2, 0, 1)
    permuted_x = [_X[index] for index in order_x]
    permuted_y = [_Y[index] for index in order_y]
    permuted_joint = [[_JOINT[row][column] for column in order_y] for row in order_x]
    permuted = estimate_joint_mass(_request(permuted_x, permuted_y, permuted_joint))
    assert permuted.x_ids == (5, 11, 7, 3)
    assert permuted.y_ids == (2, 4, 9)
    assert permuted.joint_masses_bps[1][1] == 1500
    assert permuted.x_marginals_bps == (4500, 2000, 0, 3500)
    assert permuted.y_marginals_bps == (3000, 3000, 4000)
    assert permuted.conditional_rows[0] == ((2, 3), (1, 9), (2, 9))
    assert permuted.conditional_rows[1] == ((0, 1), (3, 4), (1, 4))
    assert permuted.conditional_rows[2] is None
    assert permuted.conditional_rows[3] == ((0, 1), (2, 7), (5, 7))
    identifiers = list(range(8))
    square = [[10000 if row == 0 and column == 0 else 0 for column in identifiers] for row in identifiers]
    limited = estimate_joint_mass(_request(identifiers, identifiers, square))
    assert limited.x_marginals_bps == (10000, 0, 0, 0, 0, 0, 0, 0)
    assert limited.y_marginals_bps == (10000, 0, 0, 0, 0, 0, 0, 0)
    assert limited.conditional_rows[0] == ((1, 1),) + (((0, 1),) * 7)
    assert limited.conditional_rows[1:] == (None,) * 7


def test_reentry_accepts_the_derived_counts() -> None:
    experiment = next(
        item for item in load_catalog().discover() if item.experiment_id == JOINT_EXPERIMENT_ID
    )
    resolved = resolve_joint_mass(experiment, _request())
    assert resolve_joint_mass(experiment, resolved) == resolved


def test_preflight_rejects_invalid_joints_before_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.joint_marginal_and_conditional_mass.evaluate_joint_mass",
        rejected,
    )
    short = [[1499, 500, 0], [1000, 2500, 0], [0, 0, 0], [500, 1000, 3000]]
    long = [[1501, 500, 0], [1000, 2500, 0], [0, 0, 0], [500, 1000, 3000]]
    payloads = [
        {},
        {**_request(), "note": "extra"},
        _request(x_ids=[True, 3, 7, 5]),
        _request(joint=[[1500.0, 500, 0], [1000, 2500, 0], [0, 0, 0], [500, 1000, 3000]]),
        _request(y_ids=["4", 9, 2]),
        _request(x_ids=[11, 11, 7, 5]),
        _request(y_ids=[4, 9, 4]),
        _request(joint=[[1500, 500], [1000, 2500, 0], [0, 0, 0], [500, 1000, 3000]]),
        _request(joint=[[1500, 500, 0], [1000, 2500, 0]]),
        _request(joint=[[1500, 500, 0, 0], [1000, 2500, 0, 0], [0, 0, 0, 0], [500, 1000, 3000, 0]]),
        _request(x_ids=[], y_ids=[4], joint=[]),
        _request(x_ids=list(range(9)), y_ids=[4], joint=[[10000], *[[0] for _ in range(8)]]),
        _request(x_ids=[-1], y_ids=[4], joint=[[10000]]),
        _request(y_ids=[65536], joint=[[10000]]),
        _request(joint=short),
        _request(joint=long),
        _request(joint=[[-1]]),
        {"x_ids": _X, "y_ids": _Y},
        {**_request(), "joint_masses_bps": None},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_joint_mass(payload)
    assert calls == []
