"""Independent checks for caller-supplied latency summaries."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.supplied_latency_summary import _descriptor as descriptor
from utm_lab.estimates.supplied_latency_summary import (
    estimate_supplied_latency_summary,
    resolve_supplied_latency_summary,
)

_TOLERANCE = 1e-12
_FIXTURE = [
    0.100,
    0.019,
    0.018,
    0.017,
    0.016,
    0.015,
    0.014,
    0.013,
    0.012,
    0.011,
    0.010,
    0.009,
    0.008,
    0.007,
    0.006,
    0.005,
    0.004,
    0.003,
    0.002,
    0.001,
]


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _block_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object) -> float:
        raise AssertionError("statistical evaluation must not run")

    monkeypatch.setattr("utm_lab.estimates.supplied_latency_summary._mean", fail)
    monkeypatch.setattr("utm_lab.estimates.supplied_latency_summary._median", fail)
    monkeypatch.setattr("utm_lab.estimates.supplied_latency_summary._nearest_rank", fail)


def _with_inversions(count: int, inversions: int) -> list[float]:
    samples = [(count - index) / count for index in range(count)]
    remaining = count * (count - 1) // 2
    while remaining > inversions:
        for index in range(count - 1):
            if samples[index] > samples[index + 1]:
                samples[index], samples[index + 1] = samples[index + 1], samples[index]
                remaining -= 1
                break
    return samples


def test_tv05_fixture_mean_median_and_nearest_rank() -> None:
    result = estimate_supplied_latency_summary({"samples": _FIXTURE})
    assert result.sample_count == 20
    assert result.p95_rank == 19
    _close(result.mean, 0.0145)
    _close(result.median, 0.0105)
    _close(result.p95, 0.019)
    assert result.samples[0] == _FIXTURE[0]
    assert result.samples == tuple(_FIXTURE)
    assert result.samples[-1] == 0.001


def test_tv05_singleton_ties_and_even_middle_pair() -> None:
    single = estimate_supplied_latency_summary({"samples": [2]})
    assert single.sample_count == 1
    assert single.mean == 2.0
    assert single.median == 2.0
    assert single.p95_rank == 1
    assert single.p95 == 2.0
    tied = estimate_supplied_latency_summary({"samples": [3, 1, 1]})
    assert tied.sample_count == 3
    _close(tied.mean, 5 / 3)
    assert tied.median == 1.0
    assert tied.p95_rank == 3
    assert tied.p95 == 3.0
    assert tied.samples == (3.0, 1.0, 1.0)
    pair = estimate_supplied_latency_summary({"samples": [1, 3]})
    assert pair.sample_count == 2
    assert pair.mean == 2.0
    assert pair.median == 2.0
    assert pair.p95_rank == 2
    assert pair.p95 == 3.0
    assert pair.samples == (1.0, 3.0)


def test_tv05_integer_inputs_match_floating_point_outputs() -> None:
    integers = estimate_supplied_latency_summary({"samples": [2, 4]})
    floats = estimate_supplied_latency_summary({"samples": [2.0, 4.0]})
    assert integers.samples == floats.samples
    assert integers.mean == floats.mean
    assert integers.median == floats.median
    assert integers.p95_rank == floats.p95_rank
    assert integers.p95 == floats.p95


def test_tv05_rejects_malformed_samples_before_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_statistics(monkeypatch)
    experiment = descriptor()
    cases = [
        ({"samples": []}, "samples requires a nonempty sequence"),
        ({"samples": None}, "samples rejects explicit null"),
        ({"samples": "1"}, "samples requires a sequence"),
        ({"samples": [True]}, "samples must be finite numbers"),
        ({"samples": ["1"]}, "samples must be finite numbers"),
        ({"samples": [None]}, "samples rejects explicit null"),
        ({"samples": [float("nan")]}, "samples rejects nonfinite"),
        ({"samples": [float("inf")]}, "samples rejects nonfinite"),
        ({"samples": [0]}, "samples must be strictly positive"),
        ({"samples": [-1]}, "samples must be strictly positive"),
        ({"samples": [10**400]}, "samples magnitude exceeds"),
        ({"samples": [9]}, "samples magnitude exceeds"),
        ({"samples": [1], "sample_count": 2}, "sample_count does not match"),
    ]
    for payload, message in cases:
        with pytest.raises(ContractViolation, match=message):
            resolve_supplied_latency_summary(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_supplied_latency_summary(payload)


def test_tv05_accepts_and_rejects_latency_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_statistics(monkeypatch)
    experiment = descriptor()
    admitted = [
        [1.0] * 24,
        [8.0],
        [8.0] * 4,
        _with_inversions(21, 210),
        _with_inversions(24, 210),
        [2.0] * 12,
    ]
    for samples in admitted:
        resolve_supplied_latency_summary(experiment, {"samples": samples})
    rejected = [
        ([1.0] * 25, "sample count exceeds"),
        ([8.0] * 5, "safe accumulation exceeds"),
        (_with_inversions(22, 213), "intermediate storage exceeds"),
        ([2.0] * 13, "serialized output exceeds"),
        (_with_inversions(22, 211), "sorting work exceeds"),
    ]
    for samples, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve_supplied_latency_summary(experiment, {"samples": samples})
        with pytest.raises(ContractViolation, match=message):
            estimate_supplied_latency_summary({"samples": samples})
