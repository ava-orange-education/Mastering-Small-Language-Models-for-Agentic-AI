"""Thin Mode A handler for a scoped synthetic memory read."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import SCOPED_EXPERIMENT_ID
from utm_lab.estimates.scoped_memory_read import (
    FIXTURE,
    ScopedReadResult,
    _eligible,
    estimate_scoped_memory,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = ("records", "returned_count")
_SUMMARY = (
    "exact scope matching, verified status, expiry eligibility, declaration order, "
    "and returned count hold"
)


class ScopedMemoryHandler:
    """Read one scope at one tick and check eligibility without naming exclusions."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_scoped_memory(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: ScopedReadResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != SCOPED_EXPERIMENT_ID:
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
                    expected_summary=_SUMMARY,
                    actual_summary=_SUMMARY if complete else "the memory read failed validation",
                    reason=None if complete else "the memory read failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: ScopedReadResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    expected = tuple(record for record in FIXTURE if _eligible(record, estimate.scope, estimate.as_of))
    if estimate.records != expected or estimate.returned_count != len(expected):
        return False
    if any(not _eligible(record, estimate.scope, estimate.as_of) for record in estimate.records):
        return False
    return _outputs_match(estimate)


def _outputs_match(estimate: ScopedReadResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    table = outputs["records"].table
    if table is None or len(table.rows) != estimate.returned_count:
        return False
    for index, (row, record) in enumerate(zip(table.rows, estimate.records, strict=True)):
        if row[0].value != index:
            return False
        if row[1].reason_code != record.record_id or row[2].reason_code != record.content:
            return False
    return _scalar(outputs["returned_count"].scalar, estimate.returned_count)


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
