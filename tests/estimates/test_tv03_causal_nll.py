"""Independent causal NLL fixtures. Expected values are closed forms."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import causal_nll
from utm_lab.estimates.causal_nll import estimate_causal_nll

_LN2 = math.log(2.0)
_LN4 = math.log(4.0)
_LN6 = math.log(6.0)
_LN12 = math.log(12.0)
_TOKENS = [0, 2, 1]
_LOGITS = [[0.0, 0.0, _LN2], [_LN4, 0.0, 0.0]]


def _close(actual: float, expected: float) -> None:
    assert abs(actual - expected) <= 1e-12 + 1e-12 * abs(expected)


def _request(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {"tokens": _TOKENS, "logits": _LOGITS}
    values.update(overrides)
    return values


def test_tv03_causal_nll_matches_the_independent_fixture() -> None:
    estimate = estimate_causal_nll(_request())
    assert estimate.token_count == 3 and estimate.vocab_size == 3 and estimate.active_count == 2
    assert [loss.target_id for loss in estimate.losses] == [2, 1]
    assert [loss.target_position for loss in estimate.losses] == [1, 2]
    assert [loss.row_index for loss in estimate.losses] == [0, 1]
    for actual, expected in zip(estimate.probabilities[0], (0.25, 0.25, 0.5), strict=True):
        _close(actual, expected)
    for actual, expected in zip(estimate.probabilities[1], (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0), strict=True):
        _close(actual, expected)
    _close(estimate.losses[0].nll, _LN2)
    _close(estimate.losses[1].nll, _LN6)
    _close(estimate.total_nll, _LN12)
    _close(estimate.mean_nll, _LN12 / 2.0)
    assert estimate.perplexity is not None and estimate.perplexity_reason is None
    _close(estimate.perplexity, math.sqrt(12.0))
    _close(estimate.entropies[0], 1.5 * _LN2)
    _close(estimate.entropies[1], _LN6 - (2.0 / 3.0) * _LN4)


def test_tv03_mask_keeps_both_rows_and_drops_the_ignored_loss() -> None:
    full = estimate_causal_nll(_request())
    masked = estimate_causal_nll(_request(mask=[True, False]))
    assert masked.active_count == 1
    assert masked.losses[0].row_index == 0
    _close(masked.losses[0].nll, _LN2)
    _close(masked.total_nll, _LN2)
    _close(masked.mean_nll, _LN2)
    assert masked.perplexity is not None
    _close(masked.perplexity, 2.0)
    assert len(masked.probabilities) == 2 and len(masked.entropies) == 2
    for masked_row, full_row in zip(masked.probabilities, full.probabilities, strict=True):
        for actual, expected in zip(masked_row, full_row, strict=True):
            _close(actual, expected)
    for actual, expected in zip(masked.entropies, full.entropies, strict=True):
        _close(actual, expected)


def test_tv03_row_offset_preserves_probabilities_entropy_and_loss() -> None:
    shifted = estimate_causal_nll(
        _request(
            logits=[
                [5.0, 5.0, _LN2 + 5.0],
                [_LN4 - 2.0, -2.0, -2.0],
            ]
        )
    )
    for actual, expected in zip(shifted.probabilities[0], (0.25, 0.25, 0.5), strict=True):
        _close(actual, expected)
    for actual, expected in zip(shifted.probabilities[1], (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0), strict=True):
        _close(actual, expected)
    _close(shifted.entropies[0], 1.5 * _LN2)
    _close(shifted.entropies[1], _LN6 - (2.0 / 3.0) * _LN4)
    _close(shifted.losses[0].nll, _LN2)
    _close(shifted.losses[1].nll, _LN6)
    _close(shifted.total_nll, _LN12)
    _close(shifted.mean_nll, _LN12 / 2.0)
    assert shifted.perplexity is not None
    _close(shifted.perplexity, math.sqrt(12.0))


def test_tv03_overflow_keeps_finite_fields_and_withholds_perplexity() -> None:
    estimate = estimate_causal_nll({"tokens": [0, 1], "logits": [[1000.0, -1000.0]]})
    assert estimate.active_count == 1
    _close(estimate.losses[0].nll, 2000.0)
    _close(estimate.total_nll, 2000.0)
    _close(estimate.mean_nll, 2000.0)
    assert estimate.perplexity is None
    assert estimate.perplexity_reason == "binary64_overflow"
    assert all(math.isfinite(value) for row in estimate.probabilities for value in row)
    assert all(math.isfinite(value) for value in estimate.entropies)
    status = estimate.outputs[5].table
    assert status is not None and len(status.rows) == 1
    cell = status.rows[0][0]
    assert cell.state == "unavailable" and cell.value is None
    assert cell.reason_code == "binary64_overflow"


def test_tv03_malformed_inputs_are_rejected_before_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}
    original = causal_nll._predict

    def _counted(logits: object) -> object:
        calls["count"] += 1
        return original(logits)  # type: ignore[arg-type]

    monkeypatch.setattr(causal_nll, "_predict", _counted)
    rejected = (
        {"tokens": [0, 2], "logits": _LOGITS},
        {"tokens": _TOKENS, "logits": [[True, False, False], [0, 0, 0]]},
        {"tokens": [True, 1], "logits": [[0.0, 0.0]]},
        {"tokens": ["0", "1"], "logits": [[0.0, 0.0]]},
        {"tokens": None, "logits": [[0.0, 0.0]]},
        {"tokens": _TOKENS, "logits": [["0", "0", "0"], [0, 0, 0]]},
        {"tokens": _TOKENS, "mask": [1, 0]},
        {"tokens": _TOKENS, "mask": [True, False, True]},
        {"tokens": _TOKENS, "mask": [False, False]},
        {"tokens": _TOKENS, "mask": None},
        {"tokens": [0, 5, 1], "logits": _LOGITS, "mask": [False, True]},
        {"tokens": [5, 0], "logits": [[0.0]]},
        {"tokens": _TOKENS, "logits": [[math.inf, 0.0, 0.0], [0.0, 0.0, 0.0]]},
        {"tokens": _TOKENS, "logits": [[math.nan, 0.0, 0.0], [0.0, 0.0, 0.0]]},
        {"tokens": [0], "logits": []},
    )
    for values in rejected:
        with pytest.raises(ContractViolation) as caught:
            estimate_causal_nll(values)
        assert caught.value.code == "INVALID_PARAMETER"
    assert calls["count"] == 0


def test_tv03_declared_bounds_admit_the_inclusive_cases_and_reject_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}
    original = causal_nll._predict

    def _counted(logits: object) -> object:
        calls["count"] += 1
        return original(logits)  # type: ignore[arg-type]

    monkeypatch.setattr(causal_nll, "_predict", _counted)
    length = estimate_causal_nll({"tokens": [0] * 8, "logits": [[0.0]] * 7})
    width = estimate_causal_nll({"tokens": [0, 1], "logits": [[0.0] * 8]})
    magnitude = estimate_causal_nll({"tokens": [0, 1], "logits": [[1000, -1000]]})
    assert length.token_count == 8 and length.vocab_size == 1
    assert width.vocab_size == 8
    assert magnitude.perplexity is None
    assert calls["count"] == 3
    calls["count"] = 0
    cases = (
        ({"tokens": [0] * 9, "logits": [[0.0]] * 8}, "sequence length exceeds"),
        ({"tokens": [0, 1], "logits": [[0.0] * 9]}, "vocabulary size exceeds"),
        ({"tokens": [0] * 8, "logits": [[0.0] * 5] * 7}, "element bound"),
        ({"tokens": [0] * 8, "logits": [[0.0] * 4] * 7}, "nll work"),
        ({"tokens": [0] * 6, "logits": [[0.0, 0.0]] * 5}, "nll output"),
        ({"tokens": [0] * 3, "logits": [[0.0] * 6] * 2}, "serialized nll"),
        ({"tokens": [0, 1], "logits": [[1001.0, 0.0]]}, "magnitude"),
        ({"tokens": [0, 1], "logits": [[-1001.0, 0.0]]}, "magnitude"),
    )
    for values, message in cases:
        with pytest.raises(ContractViolation, match=message) as caught:
            estimate_causal_nll(values)
        assert caught.value.code == "INVALID_PARAMETER"
    assert calls["count"] == 0
