"""Thin Mode A handler for synthetic arithmetic proposal verification."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import ARITHMETIC_EXPERIMENT_ID
from utm_lab.estimates.synthetic_arithmetic import (
    ArithmeticVerificationResult,
    estimate_synthetic_arithmetic,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "ledger",
    "attempted",
    "accepted",
    "incorrect",
    "duplicate",
    "acceptance_rate",
)
_ACCEPTED = "accepted"
_DUPLICATE = "duplicate"
_INCORRECT = "incorrect_answer"
_STATUS_CODE = {_ACCEPTED: 1, _DUPLICATE: 2, _INCORRECT: 3}
_ZERO_ATTEMPTS = "zero_attempted_count"


class SyntheticArithmeticHandler:
    """Verify one admitted row list with a fresh deduplication set."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_synthetic_arithmetic(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, parameters))


def _passed_checks(
    estimate: ArithmeticVerificationResult,
    parameters: dict[str, object],
) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present, parameters)
    summary = (
        "row order, exact expected answers, status precedence, ordered-key "
        "deduplication, count conservation, and the acceptance rate agree"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != ARITHMETIC_EXPERIMENT_ID:
            continue
        for declared in experiment.relevant_checks:
            if declared.scope != "per_run" or not declared.mandatory:
                continue
            evidence.append(
                CheckEvidence(
                    check_id=declared.check_id,
                    revision=declared.revision,
                    scope=declared.scope,
                    status="pass" if complete else "fail",
                    mandatory=True,
                    expected_summary=summary,
                    actual_summary=summary if complete else "the verification outputs failed validation",
                    reason=None if complete else "the verification outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(
    estimate: ArithmeticVerificationResult,
    present: set[str],
    parameters: dict[str, object],
) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    rows = parameters.get("rows")
    if not isinstance(rows, (list, tuple)) or tuple(tuple(row) for row in rows) != estimate.rows:
        return False
    if len(estimate.ledger) != len(estimate.rows):
        return False
    reserved: set[tuple[int, int]] = set()
    accepted = 0
    incorrect = 0
    duplicate = 0
    for index, row in enumerate(estimate.ledger):
        left, right, proposal = estimate.rows[index]
        expected = left * right + (left - right)
        if row.row_index != index or row.left != left or row.right != right:
            return False
        if row.proposal != proposal or row.expected != expected:
            return False
        if proposal != expected:
            status = _INCORRECT
            incorrect += 1
        elif (left, right) in reserved:
            status = _DUPLICATE
            duplicate += 1
        else:
            reserved.add((left, right))
            status = _ACCEPTED
            accepted += 1
        if row.status != status:
            return False
    if (estimate.attempted, estimate.accepted, estimate.incorrect, estimate.duplicate) != (
        len(estimate.ledger),
        accepted,
        incorrect,
        duplicate,
    ):
        return False
    if accepted + incorrect + duplicate != estimate.attempted:
        return False
    if estimate.attempted == 0:
        if estimate.acceptance_rate is not None or estimate.acceptance_reason != _ZERO_ATTEMPTS:
            return False
    elif estimate.acceptance_reason is not None or estimate.acceptance_rate != accepted / estimate.attempted:
        return False
    return _outputs_match(estimate)


def _outputs_match(estimate: ArithmeticVerificationResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    ledger = outputs["ledger"]
    if ledger.table is None or len(ledger.table.rows) != len(estimate.ledger):
        return False
    for row, record in zip(ledger.table.rows, estimate.ledger, strict=True):
        expected = (
            record.row_index,
            record.left,
            record.right,
            record.proposal,
            record.expected,
            _STATUS_CODE[record.status],
        )
        if tuple(cell.value for cell in row) != expected:
            return False
        if any(cell.state != "finite" for cell in row):
            return False
    counts = {
        "attempted": estimate.attempted,
        "accepted": estimate.accepted,
        "incorrect": estimate.incorrect,
        "duplicate": estimate.duplicate,
    }
    for output_id, expected_count in counts.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.state != "finite" or scalar.value != expected_count:
            return False
    rate = outputs["acceptance_rate"].table
    if rate is None or len(rate.rows) != 1:
        return False
    cell = rate.rows[0][0]
    if estimate.acceptance_rate is None:
        return (
            cell.state == "unavailable"
            and cell.value is None
            and cell.reason_code == estimate.acceptance_reason
        )
    return cell.state == "finite" and cell.value == estimate.acceptance_rate and cell.reason_code is None
