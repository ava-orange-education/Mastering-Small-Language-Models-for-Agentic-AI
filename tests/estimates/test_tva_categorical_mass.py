"""Supplied categorical masses, with event and complement sums."""

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import CATEGORICAL_EXPERIMENT_ID
from utm_lab.estimates.categorical_distribution_and_event_mass import (
    estimate_categorical_mass,
    resolve_categorical_mass,
)

_IDS = [11, 3, 7]
_MASSES = [8000, 1500, 500]
_EVIDENCE = (
    "11:8000/10000;3:1500/10000;7:500/10000|3|1500/10000|"
    "11,7|8500/10000|3|1500/10000"
)


def _request(event, target=3, identifiers=None, masses=None):
    return {
        "vocabulary_ids": _IDS if identifiers is None else identifiers,
        "masses_bps": _MASSES if masses is None else masses,
        "target_id": target,
        "event_ids": event,
    }


def test_v15_example_keeps_event_order_and_basis_points() -> None:
    identifiers = list(_IDS)
    masses = list(_MASSES)
    event = [7, 11]
    result = estimate_categorical_mass(_request(event))
    assert identifiers == _IDS and masses == _MASSES and event == [7, 11]
    assert result.vocabulary_ids == (11, 3, 7)
    assert result.masses_bps == (8000, 1500, 500)
    assert result.target_id == 3 and result.target_mass_bps == 1500
    assert result.event_ids == (11, 7) and result.event_mass_bps == 8500
    assert result.complement_ids == (3,) and result.complement_mass_bps == 1500
    assert result.event_mass_bps + result.complement_mass_bps == 10000
    assert result.evidence == _EVIDENCE


def test_empty_full_zero_singleton_and_permutation() -> None:
    empty = estimate_categorical_mass(_request([]))
    assert empty.event_ids == () and empty.event_mass_bps == 0
    assert empty.complement_ids == (11, 3, 7) and empty.complement_mass_bps == 10000
    full = estimate_categorical_mass(_request([3, 7, 11]))
    assert full.event_ids == (11, 3, 7) and full.event_mass_bps == 10000
    assert full.complement_ids == () and full.complement_mass_bps == 0
    zero = estimate_categorical_mass(_request([], target=3, identifiers=[11, 3], masses=[10000, 0]))
    assert zero.target_mass_bps == 0
    assert zero.vocabulary_ids == (11, 3) and zero.masses_bps == (10000, 0)
    single = estimate_categorical_mass(_request([], target=65535, identifiers=[65535], masses=[10000]))
    assert single.target_mass_bps == 10000 and single.event_mass_bps == 0
    bounds = estimate_categorical_mass(
        _request([0], target=0, identifiers=[0, 65535], masses=[0, 10000])
    )
    assert bounds.target_mass_bps == 0 and bounds.event_mass_bps == 0
    assert bounds.complement_mass_bps == 10000
    permuted = estimate_categorical_mass(
        _request([7, 11], identifiers=[7, 11, 3], masses=[500, 8000, 1500])
    )
    assert permuted.vocabulary_ids == (7, 11, 3)
    assert permuted.masses_bps == (500, 8000, 1500)
    assert permuted.target_mass_bps == 1500
    assert permuted.event_ids == (7, 11) and permuted.event_mass_bps == 8500
    assert permuted.complement_ids == (3,) and permuted.complement_mass_bps == 1500


def test_reentry_accepts_the_derived_count() -> None:
    experiment = next(
        item
        for item in load_catalog().discover()
        if item.experiment_id == CATEGORICAL_EXPERIMENT_ID
    )
    resolved = resolve_categorical_mass(experiment, _request([7, 11]))
    assert resolve_categorical_mass(experiment, resolved) == resolved


def test_preflight_rejects_invalid_distributions_before_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.categorical_distribution_and_event_mass.evaluate_categorical_mass",
        rejected,
    )
    payloads = [
        {},
        {**_request([7]), "note": "extra"},
        _request([7], identifiers=[True, 3, 7]),
        _request([7], masses=[8000.0, 1500, 500]),
        _request(["7"]),
        _request([7], identifiers=[11, 11, 7], masses=[8000, 1500, 500]),
        _request([7, 7]),
        _request([4]),
        _request([7], target=4),
        _request([7], masses=[8000, 1500]),
        _request([7], masses=[7999, 1500, 500]),
        _request([7], masses=[8001, 1500, 500]),
        _request([7], identifiers=[], masses=[]),
        _request([7], identifiers=list(range(9)), masses=[10000, *([0] * 8)]),
        _request([-1]),
        _request([7], identifiers=[65536], masses=[10000]),
        {"masses_bps": _MASSES, "target_id": 3, "event_ids": []},
        {**_request([]), "vocabulary_ids": None},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_categorical_mass(payload)
    assert calls == []
