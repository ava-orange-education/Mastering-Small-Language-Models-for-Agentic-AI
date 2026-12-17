"""Synthetic arithmetic proposal verification and ordered-key deduplication."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.synthetic_arithmetic import estimate_synthetic_arithmetic

_ROWS = [
    [2, 3, 5],
    [2, 3, 5],
    [2, 3, 6],
    [3, 2, 7],
    [4, 2, 999],
    [4, 2, 10],
]
_STATUSES = [
    "accepted",
    "duplicate",
    "incorrect_answer",
    "accepted",
    "incorrect_answer",
    "accepted",
]


def _request(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {"rows": _ROWS}
    values.update(overrides)
    return values


def test_tv04_fixture_ledger_counts_and_rate() -> None:
    result = estimate_synthetic_arithmetic(_request())
    assert [row.expected for row in result.ledger] == [5, 5, 5, 7, 10, 10]
    assert [row.status for row in result.ledger] == _STATUSES
    assert [row.row_index for row in result.ledger] == [0, 1, 2, 3, 4, 5]
    assert (result.attempted, result.accepted, result.incorrect, result.duplicate) == (6, 3, 2, 1)
    assert result.acceptance_rate == 0.5
    assert result.acceptance_reason is None
    assert result.accepted + result.incorrect + result.duplicate == result.attempted


def test_tv04_empty_input_and_key_recovery() -> None:
    empty = estimate_synthetic_arithmetic(_request(rows=[]))
    assert empty.ledger == ()
    assert (empty.attempted, empty.accepted, empty.incorrect, empty.duplicate) == (0, 0, 0, 0)
    assert empty.acceptance_rate is None
    assert empty.acceptance_reason == "zero_attempted_count"
    rate = next(item for item in empty.outputs if item.output_id == "acceptance_rate").table
    assert rate is not None
    assert rate.rows[0][0].value is None
    assert rate.rows[0][0].reason_code == "zero_attempted_count"

    recovered = estimate_synthetic_arithmetic(_request(rows=[[2, 3, 1], [2, 3, 5]]))
    assert [row.status for row in recovered.ledger] == ["incorrect_answer", "accepted"]
    later = estimate_synthetic_arithmetic(_request(rows=[[2, 3, 5], [2, 3, 6]]))
    assert [row.status for row in later.ledger] == ["accepted", "incorrect_answer"]

    first = estimate_synthetic_arithmetic(_request())
    second = estimate_synthetic_arithmetic(_request())
    assert first == second
    assert second.ledger[0].status == "accepted"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rows": None}, "rows rejects explicit null"),
        ({"rows": "2,3,5"}, "rows requires a list"),
        ({"rows": [1, 2, 3]}, "rows must be triples"),
        ({"rows": [[2, 3]]}, "rows must be triples"),
        ({"rows": [[2, 3, 5, 1]]}, "rows must be triples"),
        ({"rows": [[True, 3, 5]]}, "rows must be integers"),
        ({"rows": [[2.0, 3, 5]]}, "rows must be integers"),
        ({"rows": [["2", 3, 5]]}, "rows must be integers"),
        ({"rows": [[0, 3, 5]]}, "operands must be positive"),
        ({"rows": [[2, -3, 5]]}, "operands must be positive"),
        ({"rows": [[1, 1, 2]] * 9}, "row count exceeds"),
        ({"rows": [[21, 1, 1]]}, "operand magnitude exceeds"),
        ({"rows": [[2, 3, 1000]]}, "proposal magnitude exceeds"),
        ({"rows": [[2, 3, -1000]]}, "proposal magnitude exceeds"),
        ({"rows": [[15, 15, 0]]}, "expected answer exceeds"),
        (
            {"rows": [[1, 1, 1], [1, 2, 1], [1, 3, 1], [1, 4, 1], [1, 5, 1]]},
            "deduplication state exceeds",
        ),
        ({"rows": [[12, 12, 0], [12, 12, 0], [12, 12, 0], [12, 12, 0]]}, "verification work exceeds"),
        ({"rows": [[1, 1, 190]] * 8}, "serialized verification exceeds"),
    ],
)
def test_tv04_malformed_and_over_limit_inputs_do_not_verify(
    overrides: dict[str, object],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("verification ran")

    monkeypatch.setattr("utm_lab.estimates.synthetic_arithmetic._verify", fail)
    with pytest.raises(ContractViolation, match=message):
        estimate_synthetic_arithmetic(_request(**overrides))


def test_tv04_accepted_limit_boundaries() -> None:
    admitted = (
        _request(rows=[[1, 1, 1]] * 8),
        _request(rows=[[20, 1, 39]]),
        _request(rows=[[4, 2, 999]]),
        _request(rows=[[4, 2, -999]]),
        _request(rows=[[14, 14, 0]]),
        _request(rows=[[1, 1, 1], [1, 2, 1], [1, 3, 1], [1, 4, 1]]),
        _request(rows=[[8, 8, 0]] * 4),
        _request(rows=[[1, 1, 180]] * 8),
        _request(rows=[], row_count=0),
        _request(row_count=6),
    )
    results = [estimate_synthetic_arithmetic(item) for item in admitted]
    assert results[0].attempted == 8 and results[0].accepted == 1 and results[0].duplicate == 7
    assert results[1].ledger[0].expected == 39 and results[1].ledger[0].status == "accepted"
    assert results[2].ledger[0].status == "incorrect_answer"
    assert results[3].ledger[0].status == "incorrect_answer"
    assert results[4].ledger[0].expected == 196
    assert results[5].accepted == 4
    assert results[6].attempted == 4
    assert results[7].attempted == 8
    assert results[8].acceptance_reason == "zero_attempted_count"
    assert results[9].attempted == 6
    with pytest.raises(ContractViolation, match="row_count does not match"):
        estimate_synthetic_arithmetic(_request(row_count=5))
    with pytest.raises(ContractViolation, match="row_count requires an int"):
        estimate_synthetic_arithmetic(_request(row_count=True))
    with pytest.raises(ContractViolation, match="rows is required"):
        estimate_synthetic_arithmetic({})
