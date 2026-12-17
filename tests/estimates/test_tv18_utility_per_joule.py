"""Independent fixtures for utility per joule."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import utility_per_joule as utility
from utm_lab.estimates.utility_per_joule import estimate_utility_per_joule

_ROWS = (
    ("d1", 8200, 4000),
    ("d2", 9100, 3500),
    ("d3", 7600, 2500),
)
_EVIDENCE = (
    "3|83650000|100000000|0.8365|45000000|45.0|"
    "0.018588888888888887|83650000|4500000000|"
    "d1:32800000;d2:31850000;d3:19000000"
)


def test_reference_efficiency_and_the_zero_energy_boundary() -> None:
    chosen = estimate_utility_per_joule(_request(_ROWS, 18000, 2500))
    assert chosen.products == (32800000, 31850000, 19000000)
    assert chosen.utility_numerator == 83650000
    assert chosen.utility_denominator == 100000000
    assert chosen.utility == 0.8365
    assert chosen.energy_uj == 45000000
    assert chosen.energy_j == 45.0
    assert chosen.efficiency_numerator == 83650000
    assert chosen.efficiency_denominator == 4500000000
    assert chosen.utility_per_joule == 1673 / 90000
    assert type(chosen.utility_per_joule) is float
    assert chosen.evidence == _EVIDENCE
    idle = estimate_utility_per_joule(_request(_ROWS, 0, 2500))
    instant = estimate_utility_per_joule(_request(_ROWS, 18000, 0))
    assert idle.utility == instant.utility == chosen.utility
    assert idle.energy_uj == instant.energy_uj == 0
    assert idle.energy_j == instant.energy_j == 0.0
    assert idle.utility_per_joule is None
    assert instant.utility_per_joule is None
    assert "zero_task_energy" in idle.evidence
    blank = estimate_utility_per_joule(
        _request((("d1", 0, 4000), ("d2", 0, 3500), ("d3", 0, 2500)), 18000, 2500)
    )
    assert blank.utility == 0.0
    assert type(blank.utility_per_joule) is float
    assert blank.utility_per_joule == 0.0
    assert "zero_task_energy" not in blank.evidence
    weighted = estimate_utility_per_joule(
        _request((*_ROWS, ("d4", 5000, 0)), 18000, 2500)
    )
    assert weighted.products[-1] == 0
    assert weighted.utility_numerator == chosen.utility_numerator
    bounded = estimate_utility_per_joule(_request((("d1", 10000, 10000),), 1000000, 1000000))
    assert bounded.utility == 1.0
    assert bounded.energy_uj == 1_000_000_000_000
    wide = estimate_utility_per_joule(
        _request(
            tuple((f"d{index}", 0, 0) for index in range(1, 8)) + (("d8", 10000, 10000),),
            1,
            1,
        )
    )
    assert wide.dimension_ids[-1] == "d8"
    assert len(wide.products) == 8


def test_invalid_tasks_fail_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    for values in (
        _request(_ROWS, 18000, 2500),
        _request((("a" * 16, 0, 10000),), 0, 0),
        _request((*_ROWS, ("d4", 0, 0)), 1, 1),
    ):
        estimate_utility_per_joule(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("utility per joule ran")

    monkeypatch.setattr(utility, "evaluate_utility_per_joule", _blocked)
    malformed = _request((("d1", 8200, 10000), ("d2", True, 0)), 18000, 2500)
    low = _request((("d1", 8200, 4000), ("d2", 9100, 3499), ("d3", 7600, 2500)), 18000, 2500)
    high = _request((("d1", 8200, 4000), ("d2", 9100, 3501), ("d3", 7600, 2500)), 18000, 2500)
    rejected = (
        malformed,
        low,
        high,
        _request((("d1", 8200, 10000), ("d1", 0, 0)), 1, 1),
        _request((("d.1", 0, 10000),), 1, 1),
        _request(_ROWS, 1000001, 2500),
        _request(tuple((f"d{index}", 0, 0) for index in range(9)), 1, 1),
        {**_request(_ROWS, 18000, 2500), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_utility_per_joule(values)
    assert calls == []


def _request(
    rows: tuple[tuple[object, object, object], ...],
    power: object,
    duration: object,
) -> dict[str, object]:
    return {
        "dimensions": [
            {"dimension_id": dimension, "score_bps": score, "weight_bps": weight}
            for dimension, score, weight in rows
        ],
        "average_power_mw": power,
        "duration_ms": duration,
    }
