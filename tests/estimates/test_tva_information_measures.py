"""Natural-log entropy, cross-entropy, KL, and target NLL."""

import math

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import INFORMATION_EXPERIMENT_ID
from utm_lab.estimates.categorical_information_measures import (
    COMPARISON_TOLERANCE,
    estimate_information_measures,
    resolve_information_measures,
)

_TOLERANCE = COMPARISON_TOLERANCE


def _request(identifiers, p_masses, q_masses, target):
    return {
        "vocabulary_ids": identifiers,
        "p_masses_bps": p_masses,
        "q_masses_bps": q_masses,
        "target_id": target,
    }


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def test_two_class_masses_match_the_published_nats() -> None:
    identifiers = [11, 3]
    p_masses = [5000, 5000]
    q_masses = [7500, 2500]
    result = estimate_information_measures(_request(identifiers, p_masses, q_masses, 11))
    assert identifiers == [11, 3] and p_masses == [5000, 5000] and q_masses == [7500, 2500]
    assert result.vocabulary_ids == (11, 3)
    assert result.zero_q_ids == () and result.zero_p_ids == ()
    assert _close(result.entropy_p, math.log(2))
    assert _close(result.entropy_q, 0.5623351446188083)
    assert result.cross_entropy is not None and _close(result.cross_entropy, 0.8369882167858358)
    assert result.forward_kl is not None and _close(result.forward_kl, 0.14384103622589045)
    assert result.reverse_kl is not None and _close(result.reverse_kl, 0.13081203594113697)
    assert result.target_nll is not None and _close(result.target_nll, -math.log(0.75))
    assert _close(result.cross_entropy, result.entropy_p + result.forward_kl)
    assert result.evidence == (
        "11:5000:7500;3:5000:2500|11|0.6931471805599453|0.5623351446188083|"
        "0.8369882167858358|0.14384103622589042|0.13081203594113697|0.2876820724517809"
    )


def test_one_hot_reverse_kl_is_positive_infinite() -> None:
    identifiers = [11, 3, 7]
    p_masses = [10000, 0, 0]
    q_masses = [8000, 1500, 500]
    result = estimate_information_measures(_request(identifiers, p_masses, q_masses, 11))
    assert identifiers == [11, 3, 7] and p_masses == [10000, 0, 0] and q_masses == [8000, 1500, 500]
    assert result.entropy_p == 0.0
    assert result.cross_entropy is not None and _close(result.cross_entropy, 0.2231435513142097)
    assert result.target_nll is not None and _close(result.target_nll, 0.2231435513142097)
    assert result.forward_kl is not None and _close(result.forward_kl, result.cross_entropy)
    assert result.reverse_kl is None and result.zero_p_ids == (3, 7)
    assert result.zero_q_ids == ()
    cell = {item.output_id: item for item in result.outputs}["reverse_kl"].table.rows[0][0]
    assert cell.state == "positive_infinity" and cell.value is None
    assert cell.reason_code == "zero_p_support:3,7"


def test_shared_zeros_singleton_disjoint_permutation_and_bounds() -> None:
    shared = estimate_information_measures(
        _request([11, 3, 7], [5000, 5000, 0], [5000, 5000, 0], 11)
    )
    assert shared.zero_q_ids == () and shared.zero_p_ids == ()
    assert _close(shared.entropy_p, math.log(2)) and shared.forward_kl == 0.0
    assert shared.reverse_kl == 0.0 and shared.target_nll is not None
    zero_target = estimate_information_measures(
        _request([11, 3, 7], [5000, 5000, 0], [5000, 5000, 0], 7)
    )
    assert zero_target.cross_entropy is not None and _close(zero_target.cross_entropy, math.log(2))
    assert zero_target.target_nll is None and zero_target.forward_kl == 0.0
    nll = {item.output_id: item for item in zero_target.outputs}["target_nll"].table.rows[0][0]
    assert nll.state == "positive_infinity" and nll.reason_code == "zero_q_target:7"
    single = estimate_information_measures(_request([65535], [10000], [10000], 65535))
    assert single.entropy_p == 0.0 and single.cross_entropy == 0.0 and single.target_nll == 0.0
    disjoint = estimate_information_measures(_request([11, 3], [10000, 0], [0, 10000], 11))
    assert disjoint.entropy_p == 0.0 and disjoint.entropy_q == 0.0
    assert disjoint.cross_entropy is None and disjoint.forward_kl is None and disjoint.reverse_kl is None
    assert disjoint.target_nll is None
    assert disjoint.zero_q_ids == (11,) and disjoint.zero_p_ids == (3,)
    original = [11, 3, 7]
    original_p = [10000, 0, 0]
    original_q = [8000, 1500, 500]
    permuted = estimate_information_measures(
        _request([7, 11, 3], [0, 10000, 0], [500, 8000, 1500], 11)
    )
    assert original == [11, 3, 7] and original_p == [10000, 0, 0] and original_q == [8000, 1500, 500]
    assert permuted.vocabulary_ids == (7, 11, 3)
    assert permuted.p_masses_bps == (0, 10000, 0) and permuted.q_masses_bps == (500, 8000, 1500)
    assert permuted.reverse_kl is None and permuted.zero_p_ids == (7, 3)
    assert permuted.forward_kl is not None and permuted.target_nll is not None
    assert _close(permuted.target_nll, 0.2231435513142097)
    wide = list(range(7)) + [65535]
    wide_p = [10000, *([0] * 7)]
    wide_q = [*([0] * 7), 10000]
    bounded = estimate_information_measures(_request(wide, wide_p, wide_q, 0))
    assert bounded.vocabulary_ids[0] == 0 and bounded.vocabulary_ids[-1] == 65535
    assert bounded.zero_q_ids == (0,) and bounded.zero_p_ids == (65535,)
    assert bounded.entropy_p == 0.0 and bounded.target_nll is None


def test_reentry_accepts_the_derived_count() -> None:
    experiment = next(
        item
        for item in load_catalog().discover()
        if item.experiment_id == INFORMATION_EXPERIMENT_ID
    )
    payload = _request([11, 3], [5000, 5000], [7500, 2500], 11)
    resolved = resolve_information_measures(experiment, payload)
    assert resolve_information_measures(experiment, resolved) == resolved


def test_preflight_rejects_invalid_masses_before_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.categorical_information_measures.evaluate_information_measures",
        rejected,
    )
    base = _request([11, 3], [5000, 5000], [7500, 2500], 11)
    payloads = [
        {},
        {**base, "note": "extra"},
        _request([True, 3], [5000, 5000], [7500, 2500], 11),
        _request([11, 3], [5000.0, 5000], [7500, 2500], 11),
        _request([11, 3], [5000, 5000], [7500, 2500], "11"),
        _request([11, 11], [5000, 5000], [7500, 2500], 11),
        _request([11, 3], [5000, 5000], [7500, 2500], 4),
        _request([11, 3], [10000], [7500, 2500], 11),
        _request([], [], [], 0),
        _request(list(range(9)), [10000, *([0] * 8)], [10000, *([0] * 8)], 0),
        _request([-1], [10000], [10000], -1),
        _request([65536], [10000], [10000], 65536),
        _request([11], [-1], [10000], 11),
        _request([11], [10001], [10000], 11),
        _request([11, 3], [4999, 5000], [7500, 2500], 11),
        _request([11, 3], [5000, 5000], [7501, 2500], 11),
        {"p_masses_bps": [10000], "q_masses_bps": [10000], "target_id": 11},
        {**base, "vocabulary_ids": None},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_information_measures(payload)
    assert calls == []
