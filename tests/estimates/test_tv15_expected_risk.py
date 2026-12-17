"""Independent fixtures for synthetic additive failure-mode loss."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import expected_additive_risk as risk
from utm_lab.estimates.expected_additive_risk import estimate_expected_risk

_PAIR = (("a", 1000, 10), ("b", 2000, 5))
_DEPENDENT = (("a", 8000, 10), ("b", 7000, 5))


def test_reference_totals_keep_marginal_probabilities() -> None:
    base = estimate_expected_risk(_values(_PAIR))
    assert base.numerators == (10000, 10000)
    assert base.contributions == (1.0, 1.0)
    assert base.numerator == 20000
    assert base.expected_loss == 2.0
    assert base.evidence == "20000|2.0|a:1.0,b:1.0"
    dependent = estimate_expected_risk(_values(_DEPENDENT))
    assert dependent.contributions == (8.0, 3.5)
    assert dependent.numerator == 115000
    assert dependent.expected_loss == 11.5
    assert dependent.evidence == "115000|11.5|a:8.0,b:3.5"
    zero_probability = estimate_expected_risk(_values((("a", 0, 5),)))
    assert zero_probability.numerator == 0
    assert zero_probability.contributions == (0.0,)
    assert zero_probability.expected_loss == 0.0
    zero_impact = estimate_expected_risk(_values((("a", 1000, 0),)))
    assert zero_impact.contributions == (0.0,)
    certain = estimate_expected_risk(_values((("a", 10000, 4),)))
    assert certain.numerator == 40000
    assert certain.contributions == (4.0,)
    assert certain.expected_loss == 4.0


def test_bounds_and_types_fail_before_addition(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _values(_PAIR),
        _values(_DEPENDENT),
        _values((("a", 1, 100_000),)),
        _values((("a", 1, 100_000), ("b", 1, 100_000))),
        _values(tuple((f"m{index}", 0, 0) for index in range(8))),
        {
            "modes": [["a", "1000", "10"], ["b", "2000", "5"]],
            "mode_count": 2,
        },
    )
    for values in admitted:
        estimate_expected_risk(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("additive risk ran")

    monkeypatch.setattr(risk, "evaluate_expected_risk", _blocked)
    rejected = (
        _values(()),
        _values(tuple((f"m{index}", 0, 0) for index in range(9))),
        _values((("a", 1, 10), ("a", 1, 10))),
        _values((("a", 1, 100_001),)),
        _values((("a", 1, 100_000), ("b", 1, 100_000), ("c", 1, 1))),
        _values((("a", 10001, 1),)),
        _values((("a", -1, 1),)),
        _values((("a", 1, 1_000_001),)),
        _values((("a", True, 1),)),
        _values((("a", 1.0, 1),)),
        {"modes": [{"mode_id": "a", "probability_bps": 1}]},
        {"modes": _values(_PAIR)["modes"], "note": 1},
        {**_values(_PAIR), "mode_count": 1},
        {"mode_count": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_expected_risk(values)
    assert calls == []


def _values(rows: object) -> dict[str, object]:
    modes = [
        {"mode_id": mode_id, "probability_bps": probability, "impact_units": impact}
        for mode_id, probability, impact in rows  # type: ignore[union-attr]
    ]
    return {"modes": modes}
