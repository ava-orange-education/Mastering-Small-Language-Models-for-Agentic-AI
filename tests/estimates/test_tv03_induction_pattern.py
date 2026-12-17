"""Induction pattern completion on supplied token sequences."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import induction_pattern
from utm_lab.estimates.induction_pattern import estimate_induction_pattern

_NO_MATCH = "no_match"


def test_repeated_prefix_selects_recency_and_frequency() -> None:
    estimate = estimate_induction_pattern({"tokens": [1, 2, 1, 2, 1, 3, 1]})
    assert estimate.query == 1
    assert estimate.evidence == ((0, 1, 2), (2, 3, 2), (4, 5, 3))
    assert estimate.candidates == ((2, 2, 2), (3, 1, 4))
    assert estimate.recency_id == 3
    assert estimate.frequency_id == 2
    assert estimate.status == "matched"


def test_tied_support_uses_the_later_match() -> None:
    estimate = estimate_induction_pattern({"tokens": [1, 2, 1, 3, 1]})
    assert [row[0] for row in estimate.evidence] == [0, 2]
    assert [row[2] for row in estimate.evidence] == [2, 3]
    assert estimate.candidates == ((2, 1, 0), (3, 1, 2))
    assert estimate.recency_id == 3
    assert estimate.frequency_id == 3


def test_overlapping_copies_keep_the_penultimate_match() -> None:
    estimate = estimate_induction_pattern({"tokens": [1, 1, 1]})
    assert estimate.evidence == ((0, 1, 1), (1, 2, 1))
    assert estimate.candidates == ((1, 2, 1),)
    assert estimate.recency_id == 1
    assert estimate.frequency_id == 1


def test_zero_token_is_a_real_selection() -> None:
    estimate = estimate_induction_pattern({"tokens": [0, 0]})
    assert estimate.query == 0
    assert estimate.evidence == ((0, 1, 0),)
    assert estimate.candidates == ((0, 1, 0),)
    assert estimate.recency_id == 0
    assert estimate.frequency_id == 0
    selection = estimate.outputs[2].table
    assert selection is not None
    assert selection.rows[0][0].value == 0
    assert selection.rows[0][0].state == "finite"


def test_first_seen_order_is_not_token_id_order() -> None:
    estimate = estimate_induction_pattern({"tokens": [3, 1, 3, 2, 3]})
    assert [row[0] for row in estimate.candidates] == [1, 2]
    assert estimate.recency_id == 2
    assert estimate.frequency_id == 2


def test_no_match_is_success_without_a_numeric_sentinel() -> None:
    for tokens in ([2, 3, 1], [1]):
        estimate = estimate_induction_pattern({"tokens": tokens})
        assert estimate.status == _NO_MATCH
        assert estimate.evidence == ()
        assert estimate.candidates == ()
        assert estimate.recency_id is None
        assert estimate.frequency_id is None
        assert estimate.query == tokens[-1]
        selection = estimate.outputs[2].table
        status = estimate.outputs[3].table
        evidence = estimate.outputs[0].table
        candidates = estimate.outputs[1].table
        assert selection is not None and status is not None
        assert evidence is not None and candidates is not None
        assert evidence.rows == () and candidates.rows == ()
        cells = (*selection.rows[0], status.rows[0][0])
        assert all(
            cell.state == "unavailable" and cell.value is None and cell.reason_code == _NO_MATCH
            for cell in cells
        )


def test_malformed_sequences_do_not_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"count": 0}
    original = induction_pattern._complete

    def _counted(tokens: object) -> object:
        calls["count"] += 1
        return original(tokens)  # type: ignore[arg-type]

    monkeypatch.setattr(induction_pattern, "_complete", _counted)
    rejected = (
        None,
        [],
        [True, 1],
        [1.0, 1],
        [-1, 0],
        "12",
        [1, None],
    )
    for tokens in rejected:
        with pytest.raises(ContractViolation) as caught:
            estimate_induction_pattern({"tokens": tokens})
        assert caught.value.code == "INVALID_PARAMETER"
    assert calls["count"] == 0


def test_declared_bounds_reject_before_the_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"count": 0}
    original = induction_pattern._complete

    def _counted(tokens: object) -> object:
        calls["count"] += 1
        return original(tokens)  # type: ignore[arg-type]

    monkeypatch.setattr(induction_pattern, "_complete", _counted)
    admitted = estimate_induction_pattern({"tokens": [1] * 8})
    assert admitted.status == "matched"
    assert admitted.recency_id == 1
    assert calls["count"] == 1
    cases = (
        ([1] * 17, "sequence length exceeds the declared bound"),
        ([33, 1], "token id exceeds the declared bound"),
        ([1] * 12, "pattern completion work exceeds the declared bound"),
        ([1] * 9, "serialized pattern completion exceeds the declared bound"),
    )
    for tokens, message in cases:
        with pytest.raises(ContractViolation, match=message):
            estimate_induction_pattern({"tokens": tokens})
    assert calls["count"] == 1
