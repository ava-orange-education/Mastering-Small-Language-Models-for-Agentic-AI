"""Independent cascade-cost fixtures. Expected values are not estimator calls."""

import json

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.cascade_cost import estimate_cascade_cost

_RELATIVE = 1e-12
_ABSOLUTE = 0


def _mix(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "request_volume": 1_000,
        "cost_unit": "common-cost-unit",
        "route_ids": [1, 2, 3],
        "basis_points": [7_000, 2_000, 1_000],
        "complete_path_costs": [2.0, 5.0, 20.0],
    }
    values.update(overrides)
    return values


def _close(actual: object, expected: float) -> None:
    assert type(actual) is float
    assert abs(actual - expected) <= max(_RELATIVE * abs(expected), _ABSOLUTE)


def test_tv03_reference_mix_counts_and_cost() -> None:
    estimate = estimate_cascade_cost(_mix())
    assert estimate.expected_route_counts == (700.0, 200.0, 100.0)
    assert estimate.expected_cost_per_request == 4.4
    assert estimate.expected_total_cost == 4_400.0
    assert estimate.cost_unit == "common-cost-unit"
    per_request = estimate.outputs[1].scalar
    total = estimate.outputs[2].scalar
    assert per_request is not None and per_request.unit == "common-cost-unit per request"
    assert total is not None and total.unit == "common-cost-unit"
    table = estimate.outputs[0].table
    assert table is not None
    assert table.rows[0][1].unit == "requests"
    assert "mutually exclusive" in " ".join(estimate.assumptions)
    assert "does not add separate stage or review charges" in " ".join(estimate.assumptions)


def test_tv03_fractional_volume_serializes_without_rounding_away() -> None:
    estimate = estimate_cascade_cost(_mix(request_volume=3))
    assert estimate.expected_route_counts == (2.1, 0.6, 0.3)
    assert estimate.expected_cost_per_request == 4.4
    assert estimate.expected_total_cost == 13.2
    payload = json.dumps(estimate.model_dump(mode="json"))
    assert "2.1" in payload
    assert "0.6" in payload
    assert "0.3" in payload
    assert "13.2" in payload
    restored = json.loads(payload)
    assert restored["expected_route_counts"] == [2.1, 0.6, 0.3]
    assert restored["expected_total_cost"] == 13.2


def test_tv03_zero_share_cost_and_volume_keep_the_per_request_mix() -> None:
    zeros = estimate_cascade_cost(
        _mix(basis_points=[10_000, 0, 0], complete_path_costs=[2.0, 5.0, 20.0])
    )
    assert zeros.expected_route_counts == (1_000.0, 0.0, 0.0)
    assert zeros.expected_cost_per_request == 2.0
    assert zeros.expected_total_cost == 2_000.0
    free = estimate_cascade_cost(_mix(complete_path_costs=[0.0, 0.0, 0.0]))
    assert free.expected_route_counts == (700.0, 200.0, 100.0)
    assert free.expected_cost_per_request == 0.0
    assert free.expected_total_cost == 0.0
    idle = estimate_cascade_cost(_mix(request_volume=0))
    assert idle.expected_route_counts == (0.0, 0.0, 0.0)
    assert idle.expected_total_cost == 0.0
    _close(idle.expected_cost_per_request, 4.4)


@pytest.mark.parametrize(
    "overrides",
    [
        {"request_volume": -1},
        {"request_volume": True},
        {"request_volume": "1000"},
        {"request_volume": None},
        {"request_volume": 1.0},
        {"cost_unit": ""},
        {"cost_unit": None},
        {"route_ids": [1, 1, 3]},
        {"route_ids": []},
        {"basis_points": [7_000.0, 2_000, 1_000]},
        {"basis_points": [7_000, 2_000, 999]},
        {"basis_points": [7_001, 2_000, 1_000]},
        {"basis_points": [-1, 8_000, 2_001]},
        {"complete_path_costs": [-1.0, 5.0, 20.0]},
        {"complete_path_costs": [float("nan"), 5.0, 20.0]},
        {"complete_path_costs": [True, 5.0, 20.0]},
        {"complete_path_costs": ["2", 5.0, 20.0]},
        {"route_ids": [1, 2], "basis_points": [7_000, 3_000], "complete_path_costs": [2.0, 5.0, 20.0]},
    ],
)
def test_tv03_cascade_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    with pytest.raises(ContractViolation) as caught:
        estimate_cascade_cost(_mix(**overrides))
    assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_cascade_rejects_nonfinite_total() -> None:
    with pytest.raises(ContractViolation, match="supported domain") as caught:
        estimate_cascade_cost(
            _mix(
                request_volume=10**12,
                route_ids=[1],
                basis_points=[10_000],
                complete_path_costs=[1e308],
            )
        )
    assert caught.value.code == "INVALID_PARAMETER"
