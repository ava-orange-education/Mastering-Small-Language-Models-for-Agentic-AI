"""Independent fixtures for analytical cache-path mean latency."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import cache_latency_budget as cache
from utm_lab.estimates.cache_latency_budget import (
    CacheLatencyEstimate,
    estimate_cache_latency,
)

_TOLERANCE = {"rel": 1e-12, "abs": 1e-12}


def _run(hit_ms: int, miss_ms: int, hit_bps: int, target_ms: int) -> CacheLatencyEstimate:
    return estimate_cache_latency(
        {
            "hit_ms": hit_ms,
            "miss_ms": miss_ms,
            "hit_bps": hit_bps,
            "target_ms": target_ms,
        }
    )


def _bounds(result: CacheLatencyEstimate) -> list[int] | None:
    if result.lower_bps is None or result.upper_bps is None:
        assert result.lower_bps is None and result.upper_bps is None
        return None
    return [result.lower_bps, result.upper_bps]


def test_hit_faster_and_miss_faster_intervals() -> None:
    faster = _run(12, 180, 6000, 80)
    assert faster.numerator == 792_000
    assert faster.denominator == 10_000
    assert faster.estimated_mean_ms == pytest.approx(79.2, **_TOLERANCE)
    assert faster.target_met is True
    assert _bounds(faster) == [5953, 10_000]
    below = _run(12, 180, 5952, 80)
    assert below.estimated_mean_ms == pytest.approx(80.0064, **_TOLERANCE)
    assert below.target_met is False
    assert _bounds(below) == [5953, 10_000]
    edge = _run(12, 180, 5953, 80)
    assert edge.numerator == 799_896
    assert edge.estimated_mean_ms == pytest.approx(79.9896, **_TOLERANCE)
    assert edge.target_met is True
    slower = _run(120, 20, 5000, 70)
    assert slower.numerator == 700_000
    assert slower.estimated_mean_ms == pytest.approx(70, **_TOLERANCE)
    assert slower.target_met is True
    assert _bounds(slower) == [0, 5000]
    assert _run(120, 20, 5001, 70).target_met is False
    exact = _run(120, 20, 5100, 71)
    assert exact.numerator == 710_000
    assert exact.target_met is True
    assert _bounds(exact) == [0, 5100]
    assert _run(120, 20, 5101, 71).target_met is False


def test_equal_paths_endpoints_and_empty_intervals() -> None:
    equal = _run(40, 40, 2500, 40)
    assert equal.estimated_mean_ms == pytest.approx(40, **_TOLERANCE)
    assert equal.target_met is True
    assert _bounds(equal) == [0, 10_000]
    above = _run(40, 40, 0, 41)
    assert above.target_met is True and _bounds(above) == [0, 10_000]
    below = _run(40, 40, 10_000, 39)
    assert below.target_met is False and _bounds(below) is None
    blocked = _run(12, 180, 10_000, 5)
    assert blocked.target_met is False and _bounds(blocked) is None
    assert blocked.estimated_mean_ms == pytest.approx(12, **_TOLERANCE)
    every = _run(12, 180, 0, 180)
    assert every.target_met is True and _bounds(every) == [0, 10_000]
    assert _run(120, 20, 10_000, 120).target_met is True
    assert _bounds(_run(120, 20, 0, 120)) == [0, 10_000]
    miss_only = _run(12, 180, 0, 180)
    assert miss_only.numerator == 1_800_000
    assert miss_only.estimated_mean_ms == pytest.approx(180, **_TOLERANCE)
    hit_only = _run(12, 180, 10_000, 12)
    assert hit_only.numerator == 120_000
    assert hit_only.estimated_mean_ms == pytest.approx(12, **_TOLERANCE)
    assert hit_only.target_met is True
    zeros = _run(0, 0, 0, 0)
    assert zeros.numerator == 0
    assert zeros.estimated_mean_ms == pytest.approx(0, **_TOLERANCE)
    assert zeros.target_met is True
    assert _bounds(zeros) == [0, 10_000]
    assert _run(0, 0, 10_000, 0).numerator == 0


def test_malformed_values_and_resource_bounds_fail_before_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("evaluation ran")

    monkeypatch.setattr(cache, "evaluate_cache_latency", _blocked)
    rejected = (
        {"hit_ms": True, "miss_ms": 1, "hit_bps": 0, "target_ms": 1},
        {"hit_ms": 1.0, "miss_ms": 1, "hit_bps": 0, "target_ms": 1},
        {"hit_ms": "12", "miss_ms": 1, "hit_bps": 0, "target_ms": 1},
        {"hit_ms": None, "miss_ms": 1, "hit_bps": 0, "target_ms": 1},
        {"hit_ms": -1, "miss_ms": 1, "hit_bps": 0, "target_ms": 1},
        {"hit_ms": 181, "miss_ms": 1, "hit_bps": 0, "target_ms": 1},
        {"hit_ms": 1, "miss_ms": 1.0, "hit_bps": 0, "target_ms": 1},
        {"hit_ms": 1, "miss_ms": 1, "hit_bps": 0, "target_ms": 1.0},
        {"hit_ms": 1, "miss_ms": 1, "hit_bps": -1, "target_ms": 1},
        {"hit_ms": 1, "miss_ms": 1, "hit_bps": 10_001, "target_ms": 1},
        {"hit_ms": 1, "miss_ms": 1, "hit_bps": True, "target_ms": 1},
        {"hit_ms": 1, "miss_ms": 1, "hit_bps": 0, "target_ms": -1},
        {"miss_ms": 1, "hit_bps": 0, "target_ms": 1},
        {"hit_ms": 1, "miss_ms": 1, "hit_bps": 0, "target_ms": 1, "extra": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_cache_latency(values)
    assert calls == []
    monkeypatch.undo()
    endpoint = _run(180, 180, 10_000, 180)
    assert endpoint.numerator == 1_800_000
    assert endpoint.target_met is True
    assert _bounds(endpoint) == [0, 10_000]
    corner = _run(0, 180, 10_000, 0)
    assert corner.numerator == 0
    assert corner.target_met is True
    assert _bounds(corner) == [10_000, 10_000]
    sized = _run(50, 150, 5000, 100)
    assert sized.numerator == 1_000_000
    assert _bounds(sized) == [5000, 10_000]
    with pytest.raises(ContractViolation, match="serialized output exceeds"):
        _run(100, 180, 10_000, 100)
