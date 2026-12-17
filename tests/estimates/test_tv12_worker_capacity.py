"""Independent fixtures for additive worker capacity sizing."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import worker_capacity_sizing as sizing
from utm_lab.estimates.worker_capacity_sizing import (
    WorkerCapacityEstimate,
    estimate_worker_capacity,
)


def _run(
    arrival_rate: int,
    service_rate_per_worker: int,
    worker_count: int,
    target_utilization_bps: int,
) -> WorkerCapacityEstimate:
    return estimate_worker_capacity(
        {
            "arrival_rate": arrival_rate,
            "service_rate_per_worker": service_rate_per_worker,
            "worker_count": worker_count,
            "target_utilization_bps": target_utilization_bps,
        }
    )


def test_declared_pools_match_capacity_stability_and_minima() -> None:
    missed = _run(28, 8, 4, 7000)
    assert missed.capacity == 32
    assert missed.utilization == pytest.approx(0.875, rel=1e-12, abs=1e-12)
    assert missed.stable is True
    assert missed.target_met is False
    assert missed.strict_minimum_workers == 4
    assert missed.target_minimum_workers == 5
    saturated = _run(32, 8, 4, 8000)
    assert saturated.capacity == 32
    assert saturated.utilization == pytest.approx(1, rel=1e-12, abs=1e-12)
    assert saturated.stable is False
    exact = _run(32, 8, 5, 8000)
    assert exact.capacity == 40
    assert exact.target_met is True
    assert exact.strict_minimum_workers == 5
    assert exact.target_minimum_workers == 5
    assert 10_000 * 32 == 8000 * exact.capacity
    over = _run(33, 8, 4, 8000)
    assert over.capacity == 32
    assert over.utilization == pytest.approx(33 / 32, rel=1e-12, abs=1e-12)
    assert over.stable is False
    assert over.strict_minimum_workers == 5
    assert over.target_minimum_workers == 6
    idle = _run(0, 8, 4, 7000)
    assert idle.utilization == pytest.approx(0, rel=1e-12, abs=1e-12)
    assert idle.stable is True
    assert idle.target_met is True
    assert idle.strict_minimum_workers == 1
    assert idle.target_minimum_workers == 1


def test_malformed_values_and_resource_bounds_fail_before_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("evaluation ran")

    monkeypatch.setattr(sizing, "evaluate_worker_capacity", _blocked)
    rejected = (
        {"arrival_rate": True, "service_rate_per_worker": 8, "worker_count": 4, "target_utilization_bps": 7000},
        {"arrival_rate": 1 / 1, "service_rate_per_worker": 8, "worker_count": 4, "target_utilization_bps": 7000},
        {"arrival_rate": "28", "service_rate_per_worker": 8, "worker_count": 4, "target_utilization_bps": 7000},
        {"arrival_rate": None, "service_rate_per_worker": 8, "worker_count": 4, "target_utilization_bps": 7000},
        {"arrival_rate": -1, "service_rate_per_worker": 8, "worker_count": 4, "target_utilization_bps": 7000},
        {"arrival_rate": 65, "service_rate_per_worker": 8, "worker_count": 4, "target_utilization_bps": 7000},
        {"arrival_rate": 0, "service_rate_per_worker": 0, "worker_count": 4, "target_utilization_bps": 7000},
        {"arrival_rate": 0, "service_rate_per_worker": 33, "worker_count": 1, "target_utilization_bps": 1},
        {"arrival_rate": 0, "service_rate_per_worker": 8, "worker_count": 0, "target_utilization_bps": 7000},
        {"arrival_rate": 0, "service_rate_per_worker": 8, "worker_count": 33, "target_utilization_bps": 1},
        {"arrival_rate": 0, "service_rate_per_worker": 8, "worker_count": 4, "target_utilization_bps": 0},
        {"arrival_rate": 0, "service_rate_per_worker": 8, "worker_count": 4, "target_utilization_bps": 10_000},
        {"arrival_rate": 0, "service_rate_per_worker": 9, "worker_count": 16, "target_utilization_bps": 1},
        {"arrival_rate": 0, "service_rate_per_worker": 6, "worker_count": 21, "target_utilization_bps": 8000},
        {"arrival_rate": 0, "service_rate_per_worker": 16, "worker_count": 1, "target_utilization_bps": 6251},
        {
            "arrival_rate": 0,
            "service_rate_per_worker": 8,
            "worker_count": 4,
            "target_utilization_bps": 7000,
            "extra": 1,
        },
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_worker_capacity(values)
    assert calls == []
    monkeypatch.undo()
    capacity = _run(0, 8, 16, 1)
    assert capacity.capacity == 128
    scaled = _run(0, 5, 25, 8000)
    assert scaled.capacity == 125
    assert 8000 * scaled.capacity == 1_000_000
    denominator = _run(0, 16, 1, 6250)
    assert denominator.service_rate_per_worker * denominator.target_utilization_bps == 100_000
    sized = _run(64, 1, 1, 10)
    assert sized.target_minimum_workers == 64_000
    with pytest.raises(ContractViolation, match="serialized output exceeds"):
        _run(64, 1, 1, 1)
