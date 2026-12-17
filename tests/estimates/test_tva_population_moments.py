"""Population and mass-weighted moments of one supplied list."""

import math

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import MOMENTS_EXPERIMENT_ID
from utm_lab.estimates.population_and_weighted_moments import (
    estimate_population_moments,
    resolve_population_moments,
)

_EQUAL = (
    "2:2500;4:2500;6:2500;8:2500|4|population|5/1|5/1|2.23606797749979|"
    "distribution|5/1|5/1|2.23606797749979"
)
_WEIGHTED = (
    "2:5000;4:3000;10:2000|3|population|16/3|104/9|3.3993463423951895|"
    "distribution|21/5|229/25|3.026549190084311"
)
_ZERO = "-2:10000;2:0|2|population|0/1|4/1|2.0|distribution|-2/1|0/1|0.0"


def _request(values, masses):
    return {"values": values, "masses_bps": masses}


def test_equal_weights_share_both_summaries() -> None:
    values = [2, 4, 6, 8]
    masses = [2500, 2500, 2500, 2500]
    result = estimate_population_moments(_request(values, masses))
    assert values == [2, 4, 6, 8] and masses == [2500, 2500, 2500, 2500]
    assert result.count == 4
    assert result.population_mean == (5, 1) and result.distribution_mean == (5, 1)
    assert result.population_variance == (5, 1) and result.distribution_variance == (5, 1)
    assert result.population_standard_deviation == math.sqrt(5)
    assert result.distribution_standard_deviation == math.sqrt(5)
    assert result.evidence == _EQUAL


def test_weighted_zero_mass_and_repeated_values() -> None:
    values = [2, 4, 10]
    masses = [5000, 3000, 2000]
    weighted = estimate_population_moments(_request(values, masses))
    assert values == [2, 4, 10] and masses == [5000, 3000, 2000]
    assert weighted.population_mean == (16, 3)
    assert weighted.population_variance == (104, 9)
    assert weighted.distribution_mean == (21, 5)
    assert weighted.distribution_variance == (229, 25)
    assert weighted.population_standard_deviation == math.sqrt(104) / 3
    assert weighted.distribution_standard_deviation == math.sqrt(229) / 5
    assert weighted.evidence == _WEIGHTED
    zero_values = [-2, 2]
    zero_masses = [10000, 0]
    zero = estimate_population_moments(_request(zero_values, zero_masses))
    assert zero_values == [-2, 2] and zero_masses == [10000, 0]
    assert zero.values == (-2, 2) and zero.masses_bps == (10000, 0)
    assert zero.population_mean == (0, 1) and zero.population_variance == (4, 1)
    assert zero.distribution_mean == (-2, 1) and zero.distribution_variance == (0, 1)
    assert zero.distribution_standard_deviation == 0.0
    assert zero.evidence == _ZERO
    repeated = estimate_population_moments(_request([2, 2, 4], [2500, 2500, 5000]))
    assert repeated.values == (2, 2, 4)
    assert repeated.population_mean == (8, 3) and repeated.population_variance == (8, 9)
    assert repeated.distribution_mean == (3, 1) and repeated.distribution_variance == (1, 1)
    assert repeated.population_standard_deviation == math.sqrt(8) / 3


def test_singleton_constant_permutation_and_bounds() -> None:
    single = estimate_population_moments(_request([-100], [10000]))
    assert single.count == 1
    assert single.population_mean == (-100, 1) and single.distribution_mean == (-100, 1)
    assert single.population_variance == (0, 1) and single.distribution_variance == (0, 1)
    assert single.population_standard_deviation == 0.0
    constant = estimate_population_moments(_request([100, 100, 100], [1000, 2000, 7000]))
    assert constant.population_mean == (100, 1) and constant.distribution_variance == (0, 1)
    original = [2, 4, 10]
    original_masses = [5000, 3000, 2000]
    permuted = estimate_population_moments(_request([10, 2, 4], [2000, 5000, 3000]))
    assert original == [2, 4, 10] and original_masses == [5000, 3000, 2000]
    assert permuted.values == (10, 2, 4) and permuted.masses_bps == (2000, 5000, 3000)
    assert permuted.population_mean == (16, 3) and permuted.distribution_mean == (21, 5)
    assert permuted.population_variance == (104, 9) and permuted.distribution_variance == (229, 25)
    ends = [-100, 100]
    end_masses = [0, 10000]
    bounded = estimate_population_moments(_request(ends, end_masses))
    assert ends == [-100, 100] and end_masses == [0, 10000]
    assert bounded.population_mean == (0, 1) and bounded.population_variance == (10000, 1)
    assert bounded.distribution_mean == (100, 1) and bounded.distribution_variance == (0, 1)
    assert bounded.distribution_standard_deviation == 0.0
    identifiers = [-100, 100] * 4
    masses = [1250] * 8
    full = estimate_population_moments(_request(identifiers, masses))
    assert full.count == 8
    assert full.population_mean == (0, 1) and full.population_variance == (10000, 1)
    assert full.distribution_mean == (0, 1) and full.distribution_variance == (10000, 1)
    assert full.population_standard_deviation == 100.0


def test_reentry_accepts_the_derived_count() -> None:
    experiment = next(
        item for item in load_catalog().discover() if item.experiment_id == MOMENTS_EXPERIMENT_ID
    )
    resolved = resolve_population_moments(experiment, _request([2, 4, 10], [5000, 3000, 2000]))
    assert resolve_population_moments(experiment, resolved) == resolved


def test_preflight_rejects_invalid_samples_before_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.population_and_weighted_moments.evaluate_population_moments",
        rejected,
    )
    payloads = [
        {},
        {**_request([2, 4], [5000, 5000]), "note": "extra"},
        _request([], []),
        _request([2, 4], [10000]),
        _request([True], [10000]),
        _request([2], [True]),
        _request([2.0], [10000]),
        _request(["2"], [10000]),
        _request([-101], [10000]),
        _request([101], [10000]),
        _request([0], [-1]),
        _request([0], [10001]),
        _request([2, 4], [4999, 5000]),
        _request([2, 4], [5001, 5000]),
        _request(list(range(9)), [10000, *([0] * 8)]),
        {"masses_bps": [10000]},
        {**_request([2], [10000]), "values": None},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_population_moments(payload)
    assert calls == []
