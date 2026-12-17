"""Exact shingle Jaccard, MinHash, and LSH against the declared bounds."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.minhash_lsh import estimate_minhash_lsh, token_shingles

_A = "The quick brown fox jumps"
_B = "The quick brown fox jumps over"
_ZERO_PREDICTED = "zero_predicted_positive_count"
_ZERO_ACTUAL = "zero_actual_positive_count"


def _request(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "documents": [_A, _B],
        "shingle_width": 3,
        "signature_length": 128,
        "band_count": 32,
        "threshold": 0.75,
    }
    values.update(overrides)
    return values


def test_tv04_reference_pair_and_three_band_outcomes() -> None:
    verified = estimate_minhash_lsh(_request())
    pair = verified.pairs[0]
    assert (pair.intersection_count, pair.union_count, pair.jaccard) == (3, 4, 0.75)
    assert pair.signature_matches == 84
    assert pair.minhash_estimate == 0.65625
    assert pair.exact_hit and pair.lsh_candidate and pair.verified
    assert (verified.true_positive, verified.false_positive, verified.false_negative) == (1, 0, 0)
    assert verified.precision == 1.0 and verified.precision_reason is None
    assert verified.recall == 1.0 and verified.recall_reason is None

    false_positive = estimate_minhash_lsh(_request(threshold=0.80))
    missed_verification = false_positive.pairs[0]
    assert missed_verification.signature_matches == 84
    assert missed_verification.lsh_candidate and not missed_verification.exact_hit
    assert not missed_verification.verified
    assert (false_positive.true_positive, false_positive.false_positive, false_positive.false_negative) == (
        0,
        1,
        0,
    )
    assert false_positive.precision == 0.0 and false_positive.precision_reason is None
    assert false_positive.recall is None
    assert false_positive.recall_reason == _ZERO_ACTUAL

    missed = estimate_minhash_lsh(_request(band_count=1))
    false_negative = missed.pairs[0]
    assert false_negative.signature_matches == 84
    assert false_negative.exact_hit and not false_negative.lsh_candidate
    assert not false_negative.verified
    assert (missed.true_positive, missed.false_positive, missed.false_negative) == (0, 0, 1)
    assert missed.precision is None and missed.precision_reason == _ZERO_PREDICTED
    assert missed.recall == 0.0 and missed.recall_reason is None


def test_tv04_duplicate_disjoint_short_case_and_repeated_shingles() -> None:
    duplicate = estimate_minhash_lsh(
        _request(documents=[_A, _A], signature_length=4, band_count=1, threshold=1.0)
    )
    assert duplicate.pairs[0].jaccard == 1.0
    assert duplicate.pairs[0].exact_hit and duplicate.pairs[0].verified

    disjoint = estimate_minhash_lsh(
        _request(
            documents=["alpha beta", "gamma delta"],
            shingle_width=1,
            signature_length=4,
            band_count=1,
            threshold=0.5,
        )
    )
    assert disjoint.pairs[0].intersection_count == 0
    assert disjoint.pairs[0].union_count == 4
    assert disjoint.pairs[0].jaccard == 0.0
    assert not disjoint.pairs[0].exact_hit

    assert token_shingles(["Hi"], 3) == frozenset({("Hi",)})
    assert token_shingles(["Hello", "there"], 3) == frozenset({("Hello", "there")})
    assert token_shingles(["a", "a", "a", "a"], 2) == frozenset({("a", "a")})
    assert token_shingles(["Fox"], 1) != token_shingles(["fox"], 1)

    case = estimate_minhash_lsh(
        _request(documents=["Fox", "fox"], shingle_width=1, signature_length=4, band_count=1, threshold=0.5)
    )
    assert case.pairs[0].intersection_count == 0
    repeated = estimate_minhash_lsh(
        _request(
            documents=["a a a a", "a a"],
            shingle_width=2,
            signature_length=4,
            band_count=1,
            threshold=1.0,
        )
    )
    assert repeated.pairs[0].jaccard == 1.0
    assert repeated.pairs[0].intersection_count == 1 and repeated.pairs[0].union_count == 1


def test_tv04_exclusion_order_and_stable_repetition() -> None:
    documents = ["", "c", "  ", "a", "\n", "b"]
    result = estimate_minhash_lsh(
        _request(documents=documents, shingle_width=1, signature_length=4, band_count=1, threshold=0.0)
    )
    assert result.documents == tuple(documents)
    assert documents == ["", "c", "  ", "a", "\n", "b"]
    assert result.excluded_indices == (0, 2, 4)
    assert [(pair.left_index, pair.right_index) for pair in result.pairs] == [(1, 3), (1, 5), (3, 5)]
    assert all(pair.left_index < pair.right_index for pair in result.pairs)
    assert len({(pair.left_index, pair.right_index) for pair in result.pairs}) == 3
    again = estimate_minhash_lsh(_request())
    assert again == estimate_minhash_lsh(_request())
    assert again.pairs[0].signature_matches == 84


def test_tv04_empty_collections_leave_both_ratios_unavailable() -> None:
    empty = estimate_minhash_lsh(
        _request(documents=[], shingle_width=1, signature_length=4, band_count=1, threshold=0.0)
    )
    blank = estimate_minhash_lsh(
        _request(documents=["", " \t", "\n"], shingle_width=1, signature_length=4, band_count=1, threshold=0.0)
    )
    for result in (empty, blank):
        assert result.pairs == ()
        assert result.eligible_count == 0
        assert (result.true_positive, result.false_positive, result.false_negative) == (0, 0, 0)
        assert result.precision is None and result.precision_reason == _ZERO_PREDICTED
        assert result.recall is None and result.recall_reason == _ZERO_ACTUAL
        precision = next(item for item in result.outputs if item.output_id == "precision").table
        recall = next(item for item in result.outputs if item.output_id == "recall").table
        assert precision is not None and recall is not None
        assert precision.rows[0][0].value is None and precision.rows[0][0].reason_code == _ZERO_PREDICTED
        assert recall.rows[0][0].value is None and recall.rows[0][0].reason_code == _ZERO_ACTUAL
    assert blank.excluded_indices == (0, 1, 2)
    assert blank.documents == ("", " \t", "\n")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"documents": None}, "documents rejects explicit null"),
        ({"documents": "abc"}, "documents requires a list"),
        ({"documents": [1]}, "documents must be strings"),
        ({"documents": ["\ud800"]}, "lone surrogate"),
        ({"shingle_width": True}, "shingle_width requires an int"),
        ({"shingle_width": 0}, "shingle_width must be positive"),
        ({"signature_length": False}, "signature_length requires an int"),
        ({"signature_length": -1}, "signature_length must be positive"),
        ({"band_count": 1.0}, "band_count requires an int"),
        ({"band_count": 0}, "band_count must be positive"),
        ({"signature_length": 8, "band_count": 3}, "signature length is not divisible by the band count"),
        ({"threshold": True}, "threshold requires a float"),
        ({"threshold": 1}, "threshold requires a float"),
        ({"threshold": float("nan")}, "threshold rejects nonfinite values"),
        ({"threshold": float("inf")}, "threshold rejects nonfinite values"),
        ({"threshold": -0.1}, "threshold is outside"),
        ({"threshold": 1.1}, "threshold is outside"),
        ({"documents": ["a"] * 9, "shingle_width": 1, "signature_length": 1, "band_count": 1}, "document count exceeds"),
        ({"documents": ["a" * 65], "shingle_width": 1, "signature_length": 1, "band_count": 1}, "byte count exceeds"),
        ({"documents": ["a " * 21], "shingle_width": 1, "signature_length": 1, "band_count": 1}, "token count exceeds"),
        (
            {"documents": [" ".join("abcdefghijklmnopq")], "shingle_width": 1, "signature_length": 1, "band_count": 1},
            "shingle count exceeds",
        ),
        ({"documents": ["a", "b"], "signature_length": 129, "band_count": 1}, "signature length exceeds"),
        (
            {"documents": ["a", "b"], "shingle_width": 1, "signature_length": 33, "band_count": 33},
            "band count exceeds",
        ),
        (
            {"documents": ["a", "b", "c", "d", "e"], "shingle_width": 1, "signature_length": 1, "band_count": 1},
            "eligible pair count exceeds",
        ),
        (
            {
                "documents": [" ".join("abcdefgh"), " ".join("ijklmnop")],
                "shingle_width": 1,
                "signature_length": 128,
                "band_count": 32,
            },
            "minhash work exceeds",
        ),
        (
            {
                "documents": ["a", "b", "c", "d"],
                "shingle_width": 1,
                "signature_length": 128,
                "band_count": 32,
            },
            "serialized minhash comparison exceeds",
        ),
    ],
)
def test_tv04_malformed_and_over_limit_inputs_do_not_hash(
    overrides: dict[str, object],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("MinHash ran")

    monkeypatch.setattr("utm_lab.estimates.minhash_lsh._compare", fail)
    payload = _request()
    payload.update(overrides)
    with pytest.raises(ContractViolation, match=message):
        estimate_minhash_lsh(payload)


def test_tv04_lone_surrogate_is_rejected_before_utf8_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("UTF-8 encoding ran")

    monkeypatch.setattr("utm_lab.estimates.minhash_lsh._compare", fail)
    monkeypatch.setattr("utm_lab.estimates.minhash_lsh._utf8_size", fail)
    with pytest.raises(ContractViolation, match="lone surrogate"):
        estimate_minhash_lsh(_request(documents=["\ud800"]))


def test_tv04_accepted_limit_boundaries() -> None:
    letters = "abcdefghijklmno"
    admitted = (
        _request(documents=["", " ", "\t", "\n", "\r", " \n", "\t ", "  "], shingle_width=1, signature_length=1, band_count=1, threshold=0.0),
        _request(documents=["a" * 64], shingle_width=1, signature_length=1, band_count=1, threshold=0.0),
        _request(documents=["a " * 20], shingle_width=1, signature_length=1, band_count=1, threshold=0.0),
        _request(documents=[" ".join("abcdefghijklmnop")], shingle_width=1, signature_length=1, band_count=1, threshold=0.0),
        _request(documents=["a", "b"], shingle_width=1, signature_length=128, band_count=32, threshold=0.0),
        _request(documents=["a", "b", "c", "d"], shingle_width=1, signature_length=8, band_count=2, threshold=0.0),
        _request(
            documents=[" ".join(letters[:8]), " ".join(letters[8:])],
            shingle_width=1,
            signature_length=128,
            band_count=32,
            threshold=0.0,
        ),
        _request(threshold=0.0),
        _request(documents=[_A, _A], signature_length=4, band_count=1, threshold=1.0),
    )
    results = [estimate_minhash_lsh(item) for item in admitted]
    assert results[0].eligible_count == 0 and results[0].pairs == ()
    assert len(results[3].documents[0].split()) == 16
    assert len(results[5].pairs) == 6
    assert results[6].pairs[0].signature_matches <= 128
    matched = estimate_minhash_lsh(_request(document_count=2))
    assert matched.documents == (_A, _B)
    with pytest.raises(ContractViolation, match="document_count does not match"):
        estimate_minhash_lsh(_request(document_count=1))
    with pytest.raises(ContractViolation, match="document_count requires an int"):
        estimate_minhash_lsh(_request(document_count=True))
    with pytest.raises(ContractViolation, match="documents is required"):
        estimate_minhash_lsh({"shingle_width": 1, "signature_length": 1, "band_count": 1, "threshold": 0.0})
