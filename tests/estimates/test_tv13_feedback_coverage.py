"""Independent fixtures for synthetic feedback coverage and drift."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import feedback_coverage_drift as feedback
from utm_lab.estimates.feedback_coverage_drift import estimate_feedback_coverage

_BASE = {"corrections": 2, "known_noncorrections": 6, "pending": 2}


def test_observed_rates_ignore_pending_and_total_variation_uses_the_exact_numerator() -> None:
    paired = estimate_feedback_coverage(_values(_BASE, _counts(4, 4, 2)))
    assert paired.baseline_rate == 0.25
    assert paired.current_rate == 0.5
    assert paired.baseline_coverage == 0.8
    assert paired.current_coverage == 0.8
    assert paired.baseline_observed == 8 and paired.current_observed == 8
    assert paired.baseline_total == 10 and paired.current_total == 10
    assert paired.tv_numerator == 16 and paired.tv_denominator == 64
    assert paired.total_variation == 16 / 64
    widened = estimate_feedback_coverage(_values(_BASE, _counts(4, 4, 8)))
    assert widened.current_coverage == 0.5
    assert widened.current_rate == 0.5
    assert widened.current_observed == 8 and widened.current_total == 16
    assert widened.total_variation == 0.25
    swapped = estimate_feedback_coverage(_values(_counts(4, 4, 2), _BASE))
    assert swapped.baseline_rate == paired.current_rate
    assert swapped.current_rate == paired.baseline_rate
    assert swapped.baseline_coverage == paired.current_coverage
    assert swapped.current_coverage == paired.baseline_coverage
    assert swapped.tv_numerator == paired.tv_numerator
    assert swapped.total_variation == paired.total_variation
    equal = estimate_feedback_coverage(_values(_BASE, _counts(2, 6, 9)))
    assert equal.baseline_rate == equal.current_rate == 0.25
    assert equal.tv_numerator == 0 and equal.tv_denominator == 64
    assert equal.total_variation == 0.0


def test_zero_denominators_are_typed_unavailable() -> None:
    pending = estimate_feedback_coverage(_values(_BASE, _counts(0, 0, 4)))
    assert pending.current_observed == 0 and pending.current_total == 4
    assert pending.current_coverage == 0.0
    assert pending.current_rate is None
    assert pending.total_variation is None
    assert pending.tv_numerator is None and pending.tv_denominator is None
    assert pending.evidence.endswith("|zero_observed_count")
    empty = estimate_feedback_coverage(_values(_counts(0, 0, 0), _counts(4, 4, 2)))
    assert empty.baseline_observed == 0 and empty.baseline_total == 0
    assert empty.baseline_rate is None and empty.baseline_coverage is None
    assert empty.total_variation is None
    assert empty.evidence.startswith("zero_observed_count|0.5|zero_total_count|")


def test_malformed_windows_fail_before_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _values(_counts(0, 0, 0), _counts(0, 0, 0)),
        _values(_counts(10_000, 0, 0), _counts(0, 0, 0)),
        _values(_counts(10_000, 10_000, 10_000), _counts(10_000, 0, 0)),
    )
    for values in admitted:
        estimate_feedback_coverage(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("feedback comparison ran")

    monkeypatch.setattr(feedback, "evaluate_feedback_coverage", _blocked)
    rejected = (
        _values({"corrections": True, "known_noncorrections": 0, "pending": 0}, _BASE),
        _values({"corrections": 1.0, "known_noncorrections": 0, "pending": 0}, _BASE),
        _values({"corrections": -1, "known_noncorrections": 0, "pending": 0}, _BASE),
        _values(_counts(10_001, 0, 0), _BASE),
        _values(_counts(10_000, 10_000, 10_000), _counts(10_000, 1, 0)),
        _values({"corrections": 1, "known_noncorrections": 1}, _BASE),
        _values({**_counts(1, 1, 1), "note": 1}, _BASE),
        {"baseline": _BASE},
        {**_values(_BASE, _BASE), "note": 1},
        {**_values(_BASE, _BASE), "count_total": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_feedback_coverage(values)
    assert calls == []


def _counts(corrections: int, known: int, pending: int) -> dict[str, int]:
    return {
        "corrections": corrections,
        "known_noncorrections": known,
        "pending": pending,
    }


def _values(baseline: dict[str, object], current: dict[str, object]) -> dict[str, object]:
    return {"baseline": baseline, "current": current}
