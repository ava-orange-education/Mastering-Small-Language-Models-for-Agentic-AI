"""Independent fixtures for synthetic slice error-rate comparison."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import slice_error_rate_comparison as comparison
from utm_lab.estimates.slice_error_rate_comparison import estimate_slice_error_rates

_PAIR = (("A", 100, 2), ("B", 10, 3))


def test_reference_rates_ties_and_empty_slices() -> None:
    base = estimate_slice_error_rates(_values(_PAIR))
    assert base.rates == (0.02, 0.3)
    assert base.pooled_errors == 5
    assert base.pooled_samples == 110
    assert base.pooled_rate == 5 / 110
    assert base.spread == 0.28
    assert base.minimum_id == "A" and base.maximum_id == "B"
    assert base.evidence == (
        "5/110|0.045454545454545456|0.28|A>B|A:2/100:0.02,B:3/10:0.3"
    )
    with_empty = estimate_slice_error_rates(_values((*_PAIR, ("C", 0, 0))))
    assert with_empty.rates == (0.02, 0.3, None)
    assert with_empty.pooled_errors == 5 and with_empty.pooled_samples == 110
    assert with_empty.pooled_rate == base.pooled_rate
    assert with_empty.spread == 0.28
    tied = estimate_slice_error_rates(_values((("A", 2, 1), ("B", 4, 2))))
    assert tied.rates == (0.5, 0.5)
    assert tied.spread == 0.0
    assert tied.minimum_id == "A" and tied.maximum_id == "A"
    assert tied.pooled_errors == 3 and tied.pooled_samples == 6
    quiet = estimate_slice_error_rates(_values((("A", 10, 0),)))
    assert quiet.rates == (0.0,)
    assert type(quiet.rates[0]) is float
    assert quiet.pooled_rate == 0.0
    assert quiet.spread is None
    empty = estimate_slice_error_rates(_values((("A", 0, 0), ("B", 0, 0))))
    assert empty.rates == (None, None)
    assert empty.pooled_rate is None
    assert empty.spread is None
    assert empty.evidence.startswith("0/0|zero_total_sample_count|insufficient_nonempty_slices")
    ceiling = estimate_slice_error_rates(_values((("A", 10_000, 10_000), ("B", 0, 0))))
    assert ceiling.rates == (1.0, None)
    assert ceiling.spread is None


def test_invalid_slices_fail_before_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _values(_PAIR),
        _values((("A", 10_000, 0),)),
        _values((("A", 0, 0),)),
        _values(tuple((f"s{index}", 1, 0) for index in range(8))),
        {"slices": [["A", "100", "2"], ["B", "10", "3"]], "slice_count": 2},
    )
    for values in admitted:
        estimate_slice_error_rates(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("slice comparison ran")

    monkeypatch.setattr(comparison, "evaluate_slice_error_rates", _blocked)
    rejected = (
        _values(()),
        _values(tuple((f"s{index}", 0, 0) for index in range(9))),
        _values((("A", 10, 1), ("A", 10, 1))),
        _values((("A", 10, 11),)),
        _values((("A", 10_001, 0),)),
        _values((("A", 0, -1),)),
        _values((("A", True, 0),)),
        _values((("A", 1.0, 0),)),
        _values((("A/B", 1, 0),)),
        {"slices": [{"slice_id": "A", "sample_count": 1}]},
        {**_values(_PAIR), "note": 1},
        {**_values(_PAIR), "slice_count": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_slice_error_rates(values)
    assert calls == []


def _values(rows: object) -> dict[str, object]:
    slices = [
        {"slice_id": slice_id, "sample_count": sample, "error_count": errors}
        for slice_id, sample, errors in rows  # type: ignore[union-attr]
    ]
    return {"slices": slices}
