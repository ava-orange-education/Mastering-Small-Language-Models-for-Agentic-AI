"""Independent fixtures for one fixed path of required stages."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import independent_stage_reliability as stages
from utm_lab.estimates.independent_stage_reliability import estimate_stage_reliability


def test_reference_products_keep_order_and_cannot_grow() -> None:
    five = estimate_stage_reliability({"stages": [9500, 9500, 9500, 9500, 9500]})
    assert five.stage_count == 5
    assert five.stages == (9500, 9500, 9500, 9500, 9500)
    assert five.probability == 0.7737809375
    assert five.numerator == "77378093750000000000"
    assert five.denominator == "100000000000000000000"
    four = estimate_stage_reliability({"stages": [9800, 9500, 9700, 9600]})
    assert four.probability == 0.8669472
    assert four.numerator == "8669472000000000"
    assert four.denominator == "10000000000000000"
    assert four.stages == (9800, 9500, 9700, 9600)
    reordered = estimate_stage_reliability({"stages": [9600, 9700, 9500, 9800]})
    assert reordered.numerator == four.numerator
    assert reordered.denominator == four.denominator
    assert reordered.probability == four.probability
    assert reordered.stages == (9600, 9700, 9500, 9800)
    extended = estimate_stage_reliability({"stages": [9800, 9500, 9700, 9600, 9999]})
    held = estimate_stage_reliability({"stages": [9800, 9500, 9700, 9600, 10000]})
    stopped = estimate_stage_reliability({"stages": [9800, 9500, 9700, 9600, 0]})
    assert extended.probability < four.probability
    assert held.probability == four.probability
    assert stopped.probability == 0.0
    one = estimate_stage_reliability({"stages": [9500]})
    assert one.probability == 0.95
    assert one.numerator == "9500" and one.denominator == "10000"
    zero = estimate_stage_reliability({"stages": [0]})
    assert zero.probability == 0.0
    assert type(zero.probability) is float
    assert zero.numerator == "0" and zero.denominator == "10000"
    certain = estimate_stage_reliability({"stages": [10000] * 8})
    assert certain.probability == 1.0
    assert certain.numerator == certain.denominator == str(10**32)
    tiny = estimate_stage_reliability({"stages": [1] * 8})
    assert tiny.numerator == "1"
    assert tiny.denominator == str(10**32)
    assert tiny.probability == 1e-32


def test_invalid_paths_fail_before_the_product(monkeypatch: pytest.MonkeyPatch) -> None:
    for values in (
        {"stages": [9500]},
        {"stages": [0, 5000]},
        {"stages": [10000] * 8, "stage_count": 8},
    ):
        estimate_stage_reliability(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("stage reliability ran")

    monkeypatch.setattr(stages, "evaluate_stage_reliability", _blocked)
    rejected = (
        {"stages": []},
        {"stages": [10000] * 9},
        {"stages": [0, 10001]},
        {"stages": [0, -1]},
        {"stages": [0, True]},
        {"stages": [0, 1.0]},
        {"stages": [0, "0"]},
        {"stages": 9500},
        {"stage_count": 1},
        {"stages": [9500], "note": 1},
        {"stages": [9500, 9500], "stage_count": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_stage_reliability(values)
    assert calls == []
