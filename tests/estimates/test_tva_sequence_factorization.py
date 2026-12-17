"""Exact autoregressive products, score masks, and tagged boundaries."""

import math

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import FACTORIZATION_EXPERIMENT_ID
from utm_lab.estimates.autoregressive_sequence_factorization import (
    estimate_sequence_factorization,
    resolve_sequence_factorization,
)

_VOCAB = [11, 3]
_OBSERVED = [11, 3, 11]
_ROWS = [[8000, 2000], [2500, 7500], [5000, 5000]]


def _request(vocabulary, observed, rows, mask):
    return {
        "vocabulary_ids": vocabulary,
        "observed_ids": observed,
        "conditional_masses_bps": rows,
        "score_mask": mask,
    }


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def test_published_masks_and_exact_products() -> None:
    vocabulary = list(_VOCAB)
    observed = list(_OBSERVED)
    rows = [list(row) for row in _ROWS]
    partial = estimate_sequence_factorization(_request(vocabulary, observed, rows, [True, False, True]))
    assert vocabulary == _VOCAB and observed == _OBSERVED and rows == _ROWS
    assert partial.selected_masses_bps == (8000, 7500, 5000)
    assert partial.full_probability == (3, 10)
    assert partial.evidence.startswith("empty:11:8000:1|11:3:7500:0|11,3:11:5000:1|3/10|")
    assert _close(partial.full_log_probability, math.log(3) - math.log(10))
    assert partial.scored_probability == (2, 5) and partial.scored_count == 2
    total = -(math.log(2) - math.log(5))
    assert _close(partial.total_nll, total) and _close(partial.mean_nll, total / 2)
    complete = estimate_sequence_factorization(_request(_VOCAB, _OBSERVED, _ROWS, [True, True, True]))
    assert complete.scored_probability == (3, 10) and complete.scored_count == 3
    assert _close(complete.total_nll, -(math.log(3) - math.log(10)))
    assert _close(complete.mean_nll, complete.total_nll / 3)
    hidden = estimate_sequence_factorization(_request(_VOCAB, _OBSERVED, _ROWS, [False, False, False]))
    assert hidden.scored_probability == (1, 1) and hidden.scored_count == 0
    assert hidden.total_nll == 0.0 and hidden.mean_nll_reason == "empty_score"
    assert hidden.full_probability == (3, 10)


def test_zero_factors_permutation_bounds_and_repetition() -> None:
    zero_rows = [[0, 10000], [2500, 7500], [5000, 5000]]
    scored_zero = estimate_sequence_factorization(
        _request(_VOCAB, _OBSERVED, zero_rows, [True, True, True])
    )
    assert scored_zero.full_probability == (0, 1)
    assert scored_zero.full_log_reason == "zero_factor:0"
    assert scored_zero.full_log_probability is None
    assert scored_zero.total_nll_reason == "zero_scored_factor:0"
    assert scored_zero.mean_nll_reason == "zero_scored_factor:0"
    masked_zero = estimate_sequence_factorization(
        _request(_VOCAB, _OBSERVED, zero_rows, [False, True, True])
    )
    assert masked_zero.full_log_reason == "zero_factor:0"
    assert masked_zero.scored_probability == (3, 8) and masked_zero.scored_count == 2
    assert masked_zero.total_nll_reason is None
    assert _close(masked_zero.total_nll, -(math.log(3) - math.log(8)))
    permuted = estimate_sequence_factorization(
        _request(
            [3, 11],
            _OBSERVED,
            [[2000, 8000], [7500, 2500], [5000, 5000]],
            [True, False, True],
        )
    )
    assert permuted.selected_masses_bps == (8000, 7500, 5000)
    assert permuted.full_probability == (3, 10) and permuted.scored_probability == (2, 5)
    single = estimate_sequence_factorization(_request([11], [11], [[10000]], [True]))
    assert single.full_probability == (1, 1) and single.full_log_probability == 0.0
    assert single.total_nll == 0.0 and single.mean_nll == 0.0
    certain = estimate_sequence_factorization(
        _request([11, 3], [11, 11], [[10000, 0], [10000, 0]], [True, True])
    )
    assert certain.full_probability == (1, 1) and certain.selected_masses_bps == (10000, 10000)
    vocabulary = list(range(8))
    row = [1, 9999, 0, 0, 0, 0, 0, 0]
    wide = estimate_sequence_factorization(
        _request(vocabulary, [0] * 8, [list(row) for _item in range(8)], [True] * 8)
    )
    assert wide.full_probability == (1, 10**32)
    assert wide.scored_probability == (1, 10**32) and wide.scored_count == 8
    assert wide.full_log_reason is None and wide.observed_ids == tuple([0] * 8)


def test_reentry_accepts_the_derived_counts() -> None:
    experiment = next(
        item
        for item in load_catalog().discover()
        if item.experiment_id == FACTORIZATION_EXPERIMENT_ID
    )
    resolved = resolve_sequence_factorization(
        experiment,
        _request(_VOCAB, _OBSERVED, _ROWS, [True, False, True]),
    )
    assert resolve_sequence_factorization(experiment, resolved) == resolved


def test_preflight_rejects_invalid_rows_before_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.autoregressive_sequence_factorization.evaluate_sequence_factorization",
        rejected,
    )
    base = _request(_VOCAB, _OBSERVED, _ROWS, [True, False, True])
    masked_bad = [list(row) for row in _ROWS]
    masked_bad[1] = [2500, 7400]
    payloads = [
        {},
        {**base, "note": "extra"},
        _request([True, 3], _OBSERVED, _ROWS, [True, False, True]),
        _request(_VOCAB, [11.0, 3, 11], _ROWS, [True, False, True]),
        _request([11, 11], [11], [[10000]], [True]),
        _request(_VOCAB, [5, 3, 11], _ROWS, [True, False, True]),
        _request(_VOCAB, _OBSERVED, _ROWS, [1, 0, 1]),
        _request(_VOCAB, _OBSERVED, masked_bad, [True, False, True]),
        _request([], [], [], []),
        _request(list(range(9)), [0], [[10000]], [True]),
        _request([-1], [0], [[10000]], [True]),
        _request([65536], [65536], [[10000]], [True]),
        _request(_VOCAB, _OBSERVED[:2], _ROWS, [True, False]),
        {"observed_ids": _OBSERVED, "conditional_masses_bps": _ROWS, "score_mask": [True, False, True]},
        {**base, "vocabulary_ids": None},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_sequence_factorization(payload)
    assert calls == []
