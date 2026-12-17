"""Row-level verification of synthetic arithmetic proposals.

Each row is an integer triple [a, b, proposed_answer]. The expected answer is
a*b + (a-b), computed with exact integers. Status precedence is
incorrect_answer, then duplicate, then accepted. Only an accepted row reserves
the ordered key (a, b). (a, b) and (b, a) are distinct when a != b. Wrong
answers never reserve a key. Every run starts with an empty deduplication set.

The row ledger and this ordered-seed deduplication are supplementary to
C04-W04 and Code 4.5.py. Figure 4.4 is pipeline context.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import ARITHMETIC_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_ROWS = 8
_MAX_OPERAND = 20
_MAX_PROPOSAL = 999
_MAX_EXPECTED = 200
_MAX_DEDUP = 4
_MAX_WORK = 32
_SERIALIZED_CELL_BYTES = 100
_SERIALIZED_OVERHEAD_BYTES = 2_000
_MAX_SERIALIZED_BYTES = 7_000
_LABEL = "deterministic synthetic arithmetic proposal verification"
_ZERO_ATTEMPTS = "zero_attempted_count"
_DERIVED_KEYS = ("row_count",)
_ACCEPTED = "accepted"
_DUPLICATE = "duplicate"
_INCORRECT = "incorrect_answer"
_STATUS_CODE = {_ACCEPTED: 1, _DUPLICATE: 2, _INCORRECT: 3}
StatusName = Literal["accepted", "duplicate", "incorrect_answer"]
_RECORDED_ASSUMPTIONS = (
    "expected = a*b + (a-b), using exact integer arithmetic on each row.",
    "incorrect_answer wins when the proposal differs from expected.",
    "A correct proposal whose ordered key (a, b) was already accepted is duplicate.",
    "A correct proposal whose ordered key is new is accepted and reserves that key.",
    "Wrong answers never reserve a key. (a, b) and (b, a) are distinct when a != b.",
    "Each run starts with an empty ordered-seed deduplication set.",
    "acceptance_rate = accepted / attempted. Zero attempts are unavailable.",
    "The unavailable reason is zero_attempted_count, with no numeric value.",
    "The row ledger and ordered-seed deduplication are supplementary.",
    "Figure 4.4 is pipeline context for the synthetic verification rows.",
    (
        "Bounds: 8 rows; operand 20; proposal magnitude 999; expected magnitude 200; "
        "4 distinct ordered keys; work is rows * max(a, b), at most 32; "
        "serialized bytes are (4 * rows + sum(abs(proposal)) // 80) * 100 + 2000, "
        "at most 7000."
    ),
)


class LedgerRow(BaseModel):
    """One verified proposal in input order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_index: StrictInt
    left: StrictInt
    right: StrictInt
    proposal: StrictInt
    expected: StrictInt
    status: StatusName


class ArithmeticVerificationResult(BaseModel):
    """Ordered ledger and the acceptance counts for one fresh run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: tuple[tuple[int, int, int], ...]
    ledger: tuple[LedgerRow, ...]
    attempted: StrictInt
    accepted: StrictInt
    incorrect: StrictInt
    duplicate: StrictInt
    acceptance_rate: float | None
    acceptance_reason: StrictStr | None
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_synthetic_arithmetic(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and bound every triple before building a ledger."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if "rows" in supplied:
        _rows(supplied["rows"])
    resolved = _checked(experiment, supplied)
    rows = _rows(resolved["rows"])
    _bounds(rows)
    if claimed["row_count"] is not None and claimed["row_count"] != len(rows):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "row_count does not match the supplied rows",
        )
    resolved["rows"] = rows
    resolved["row_count"] = len(rows)
    return _checked(experiment, resolved)


def estimate_synthetic_arithmetic(
    raw: Mapping[str, Any] | None = None,
) -> ArithmeticVerificationResult:
    """Validate proposal rows, then verify them with a fresh deduplication set."""
    experiment = _descriptor()
    resolved = resolve_synthetic_arithmetic(experiment, {} if raw is None else raw)
    return _verify(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == ARITHMETIC_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged arithmetic verification descriptor is missing")


def _checked(experiment: ExperimentDescriptor, values: Mapping[str, Any]) -> dict[str, Any]:
    resolved = resolve_parameters(
        experiment.parameter_specs,
        values,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )
    return validate_resolved_parameters(
        experiment.parameter_specs,
        resolved,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )


def _rows(value: object) -> tuple[tuple[int, int, int], ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "rows rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "rows requires a list")
    rows: list[tuple[int, int, int]] = []
    for item in value:
        if isinstance(item, (str, bytes)) or not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ContractViolation("INVALID_PARAMETER", "rows must be triples")
        numbers: list[int] = []
        for number in item:
            if type(number) is not int:
                raise ContractViolation("INVALID_PARAMETER", "rows must be integers")
            numbers.append(number)
        left, right, proposal = numbers
        if left <= 0 or right <= 0:
            raise ContractViolation("INVALID_PARAMETER", "operands must be positive")
        rows.append((left, right, proposal))
    return tuple(rows)


def _bounds(rows: Sequence[tuple[int, int, int]]) -> None:
    if len(rows) > _MAX_ROWS:
        raise ContractViolation("INVALID_PARAMETER", "row count exceeds the declared bound")
    if any(left > _MAX_OPERAND or right > _MAX_OPERAND for left, right, _proposal in rows):
        raise ContractViolation("INVALID_PARAMETER", "operand magnitude exceeds the declared bound")
    if any(abs(proposal) > _MAX_PROPOSAL for _left, _right, proposal in rows):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "proposal magnitude exceeds the declared bound",
        )
    if any(abs(_expected(left, right)) > _MAX_EXPECTED for left, right, _proposal in rows):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "expected answer exceeds the declared bound",
        )
    if _distinct_keys(rows) > _MAX_DEDUP:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "deduplication state exceeds the declared bound",
        )
    if _work(rows) > _MAX_WORK:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "verification work exceeds the declared bound",
        )
    if _serialized_bytes(rows) > _MAX_SERIALIZED_BYTES:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized verification exceeds the declared bound",
        )


def _expected(left: int, right: int) -> int:
    return left * right + (left - right)


def _distinct_keys(rows: Sequence[tuple[int, int, int]]) -> int:
    return len({(left, right) for left, right, _proposal in rows})


def _work(rows: Sequence[tuple[int, int, int]]) -> int:
    if not rows:
        return 0
    return len(rows) * max(max(left, right) for left, right, _proposal in rows)


def _serialized_bytes(rows: Sequence[tuple[int, int, int]]) -> int:
    elements = 4 * len(rows) + sum(abs(proposal) for _left, _right, proposal in rows) // 80
    return elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES


def _verify(
    experiment: ExperimentDescriptor,
    resolved: Mapping[str, Any],
) -> ArithmeticVerificationResult:
    rows = tuple(resolved["rows"])
    reserved: set[tuple[int, int]] = set()
    ledger: list[LedgerRow] = []
    for index, (left, right, proposal) in enumerate(rows):
        expected = _expected(left, right)
        if proposal != expected:
            status: StatusName = _INCORRECT
        elif (left, right) in reserved:
            status = _DUPLICATE
        else:
            reserved.add((left, right))
            status = _ACCEPTED
        ledger.append(
            LedgerRow(
                row_index=index,
                left=left,
                right=right,
                proposal=proposal,
                expected=expected,
                status=status,
            )
        )
    accepted = sum(row.status == _ACCEPTED for row in ledger)
    incorrect = sum(row.status == _INCORRECT for row in ledger)
    duplicate = sum(row.status == _DUPLICATE for row in ledger)
    if not ledger:
        rate: float | None = None
        reason: str | None = _ZERO_ATTEMPTS
    else:
        rate = accepted / len(ledger)
        reason = None
    return ArithmeticVerificationResult(
        rows=rows,
        ledger=tuple(ledger),
        attempted=len(ledger),
        accepted=accepted,
        incorrect=incorrect,
        duplicate=duplicate,
        acceptance_rate=rate,
        acceptance_reason=reason,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(ledger, accepted, incorrect, duplicate, rate, reason),
    )


def _outputs(
    ledger: Sequence[LedgerRow],
    accepted: int,
    incorrect: int,
    duplicate: int,
    rate: float | None,
    reason: str | None,
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (
            ScalarValue(state="finite", value=row.row_index, unit="index"),
            ScalarValue(state="finite", value=row.left, unit="count"),
            ScalarValue(state="finite", value=row.right, unit="count"),
            ScalarValue(state="finite", value=row.proposal, unit="count"),
            ScalarValue(state="finite", value=row.expected, unit="count"),
            ScalarValue(state="finite", value=_STATUS_CODE[row.status], unit="count"),
        )
        for row in ledger
    )
    return (
        _table(
            "ledger",
            ("row_index", "left", "right", "proposal", "expected", "status"),
            ("int", "int", "int", "int", "int", "int"),
            rows,
        ),
        _count("attempted", len(ledger)),
        _count("accepted", accepted),
        _count("incorrect", incorrect),
        _count("duplicate", duplicate),
        _table(
            "acceptance_rate",
            ("acceptance_rate",),
            ("tagged_scalar",),
            ((_rate(rate, reason),),),
        ),
    )


def _rate(value: float | None, reason: str | None) -> ScalarValue:
    if value is None:
        return ScalarValue(state="unavailable", reason_code=reason or _ZERO_ATTEMPTS, unit="ratio")
    return ScalarValue(state="finite", value=value, unit="ratio")


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
