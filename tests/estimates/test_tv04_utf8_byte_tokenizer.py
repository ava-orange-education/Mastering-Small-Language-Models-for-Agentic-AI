"""UTF-8 byte baseline. Expected byte ids are the strict UTF-8 encoding."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import utf8_byte_tokenizer
from utm_lab.estimates.utf8_byte_tokenizer import estimate_utf8_byte_tokenizer

_TERMS = ["abc", "é", "e\u0301", "🙂", ""]
_BYTES = (
    (97, 98, 99),
    (195, 169),
    (101, 204, 129),
    (240, 159, 153, 130),
    (),
)


def _close(actual: float, expected: float) -> None:
    assert abs(actual - expected) <= 1e-12 + 1e-12 * abs(expected)


def test_tv04_fixture_preserves_bytes_counts_and_round_trips() -> None:
    estimate = estimate_utf8_byte_tokenizer({"terms": _TERMS})
    assert estimate.terms == tuple(_TERMS)
    assert estimate.byte_ids == _BYTES
    assert estimate.code_point_counts == (3, 1, 2, 1, 0)
    assert estimate.token_counts == (3, 2, 3, 4, 0)
    for actual, expected in zip(estimate.ratios, (1.0, 2.0, 1.5, 4.0, 0.0), strict=True):
        _close(actual, expected)
    _close(estimate.unweighted_mean, 1.7)
    assert estimate.weighted_ratio is not None
    _close(estimate.weighted_ratio, 12 / 7)
    assert estimate.warning is True
    assert estimate.round_trips == (True, True, True, True, True)
    assert estimate.sequence_round_trip is True
    assert estimate.terms[1] != estimate.terms[2]


def test_tv04_empty_inputs_leave_the_weighted_ratio_unavailable() -> None:
    empty = estimate_utf8_byte_tokenizer({"terms": []})
    assert empty.unweighted_mean == 0.0
    assert empty.weighted_ratio is None
    assert empty.weighted_reason == "zero_code_point_denominator"
    assert empty.warning is False
    blanks = estimate_utf8_byte_tokenizer({"terms": ["", ""]})
    assert blanks.ratios == (0.0, 0.0)
    assert blanks.unweighted_mean == 0.0
    assert blanks.weighted_ratio is None
    assert blanks.round_trips == (True, True)
    assert blanks.sequence_round_trip is True
    cell = blanks.outputs[3].table
    assert cell is not None
    assert cell.rows[0][0].state == "unavailable"
    assert cell.rows[0][0].value is None


def test_tv04_whitespace_and_half_mean_keep_their_exact_text() -> None:
    spaced = estimate_utf8_byte_tokenizer({"terms": [" \t\n", " a "]})
    assert spaced.terms == (" \t\n", " a ")
    assert spaced.round_trips == (True, True)
    assert spaced.sequence_round_trip is True
    half = estimate_utf8_byte_tokenizer({"terms": ["a", ""]})
    _close(half.unweighted_mean, 0.5)
    assert half.warning is False
    assert half.weighted_ratio == 1.0


def test_tv04_invalid_terms_do_not_encode_or_diagnose(monkeypatch: pytest.MonkeyPatch) -> None:
    encoded = {"count": 0}
    diagnosed = {"count": 0}
    original_measure = utf8_byte_tokenizer._measure
    original_diagnose = utf8_byte_tokenizer._diagnose

    def _measure(terms: object) -> object:
        encoded["count"] += 1
        return original_measure(terms)  # type: ignore[arg-type]

    def _diagnose(experiment: object, terms: object) -> object:
        diagnosed["count"] += 1
        return original_diagnose(experiment, terms)  # type: ignore[arg-type]

    monkeypatch.setattr(utf8_byte_tokenizer, "_measure", _measure)
    monkeypatch.setattr(utf8_byte_tokenizer, "_diagnose", _diagnose)
    rejected = (
        None,
        "abc",
        [1],
        [None],
        [True],
        ["\ud800"],
        ["a\udfff"],
    )
    for terms in rejected:
        with pytest.raises(ContractViolation) as caught:
            estimate_utf8_byte_tokenizer({"terms": terms})
        assert caught.value.code == "INVALID_PARAMETER"
    assert encoded["count"] == 0
    assert diagnosed["count"] == 0


def test_tv04_declared_bounds_admit_one_boundary_and_reject_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnosed = {"count": 0}
    original = utf8_byte_tokenizer._diagnose

    def _diagnose(experiment: object, terms: object) -> object:
        diagnosed["count"] += 1
        return original(experiment, terms)  # type: ignore[arg-type]

    monkeypatch.setattr(utf8_byte_tokenizer, "_diagnose", _diagnose)
    boundary = estimate_utf8_byte_tokenizer({"terms": ["a"] * 6})
    wide = estimate_utf8_byte_tokenizer({"terms": ["🙂" * 4]})
    worked = estimate_utf8_byte_tokenizer({"terms": ["a" * 8, "a" * 7]})
    assert boundary.token_counts == (1, 1, 1, 1, 1, 1)
    assert wide.token_counts == (16,)
    assert worked.code_point_counts == (8, 7)
    assert diagnosed["count"] == 3
    cases = (
        (["a"] * 7, "term count exceeds"),
        (["a" * 9], "code points per term exceed"),
        (["aaaa"] * 6, "code point count exceeds"),
        (["🙂" * 5], "bytes per term exceed"),
        (["🙂" * 3, "🙂" * 3, "🙂"], "byte count exceeds"),
        (["a" * 8, "a" * 8], "tokenizer work exceeds"),
        (["aa"] * 6, "serialized tokenizer diagnostic exceeds"),
    )
    for terms, message in cases:
        with pytest.raises(ContractViolation, match=message):
            estimate_utf8_byte_tokenizer({"terms": terms})
    assert diagnosed["count"] == 3
