"""Independent fixtures for one synthetic schema-violation window."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import schema_violation_rate as violation
from utm_lab.estimates.schema_violation_rate import estimate_schema_violation


def test_finite_rates_and_the_empty_window() -> None:
    sample = estimate_schema_violation(_window(100, 11))
    assert sample.total_responses == 100
    assert sample.invalid_responses == 11
    assert sample.rate == 0.11
    assert type(sample.rate) is float
    assert sample.evidence == "100|11|0.11"
    clean = estimate_schema_violation(_window(100, 0))
    assert clean.rate == 0.0
    assert type(clean.rate) is float
    assert clean.evidence == "100|0|0.0"
    full = estimate_schema_violation(_window(100, 100))
    assert full.rate == 1.0
    assert type(full.rate) is float
    ceiling = estimate_schema_violation(_window(10_000, 10_000))
    assert ceiling.rate == 1.0
    assert ceiling.evidence == "10000|10000|1.0"
    empty = estimate_schema_violation(_window(0, 0))
    assert empty.rate is None
    assert empty.evidence == "0|0|zero_total_responses"
    cell = empty.outputs[2].table
    assert cell is not None
    assert cell.rows[0][0].state == "unavailable"
    assert cell.rows[0][0].reason_code == "zero_total_responses"
    assert cell.rows[0][0].value is None
    zero_cell = clean.outputs[2].table
    assert zero_cell is not None
    assert zero_cell.rows[0][0].state == "finite"
    assert zero_cell.rows[0][0].value == 0.0


def test_invalid_windows_fail_before_the_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    for values in (_window(100, 11), _window(100, 0), _window(0, 0), _window(10_000, 10_000)):
        estimate_schema_violation(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("schema violation rate ran")

    monkeypatch.setattr(violation, "evaluate_schema_violation", _blocked)
    rejected = (
        _window(0, 1),
        _window(100, 101),
        _window(10_001, 0),
        _window(0, 10_001),
        _window(-1, 0),
        _window(1, -1),
        _window(True, 0),
        _window(1.0, 0),
        _window("100", 0),
        {"total_responses": 100},
        {**_window(100, 11), "note": 1},
        _window(None, 0),
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_schema_violation(values)
    assert calls == []


def _window(total: object, invalid: object) -> dict[str, object]:
    return {"total_responses": total, "invalid_responses": invalid}
