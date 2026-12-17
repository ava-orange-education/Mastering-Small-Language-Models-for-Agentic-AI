"""Thin Mode A handler for synthetic dataset-snapshot gates."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import SNAPSHOT_EXPERIMENT_ID
from utm_lab.estimates.dataset_snapshot_validation import (
    DatasetSnapshotValidation,
    _Snapshot,
    estimate_dataset_snapshot,
    evaluate_dataset_snapshot,
    snapshot_evidence,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "schema",
    "duplicates",
    "label_consistency",
    "forbidden_content",
    "distribution_shift",
    "snapshot_passed",
    "record_count",
    "pass_count",
    "fail_count",
    "not_run_count",
)
_SUMMARY = "ordered snapshot gates and sanitized counts match the selected fixture"
_FAIL = "the dataset snapshot validation failed its internal check"
_CODE = {"pass": 1, "fail": 2, "not_run": 3}


class DatasetSnapshotHandler:
    """Validate one selected synthetic snapshot and record sanitized gates."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_dataset_snapshot(parameters)
        measured = evaluate_dataset_snapshot(parameters["fixture"])
        return HandlerResult(
            outputs=estimate.outputs,
            checks=_passed_checks(estimate, measured),
        )


def _passed_checks(
    estimate: DatasetSnapshotValidation,
    measured: _Snapshot,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != SNAPSHOT_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else _FAIL,
                    evidence_reference=estimate.evidence if complete else None,
                    reason=None if complete else _FAIL,
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: DatasetSnapshotValidation, measured: _Snapshot) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.statuses != measured.statuses or estimate.fixture != measured.fixture:
        return False
    if snapshot_evidence(measured.statuses) != estimate.evidence:
        return False
    if estimate.snapshot_passed != measured.snapshot_passed:
        return False
    if estimate.record_count != measured.record_count:
        return False
    if estimate.pass_count != measured.pass_count or estimate.fail_count != measured.fail_count:
        return False
    if estimate.not_run_count != measured.not_run_count:
        return False
    return _outputs_match(estimate)


def _outputs_match(estimate: DatasetSnapshotValidation) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    coded = all(
        _count(outputs[name].scalar, _CODE[status])
        for name, status in zip(_REQUIRED_OUTPUTS[:5], estimate.statuses, strict=True)
    )
    return (
        coded
        and _count(outputs["snapshot_passed"].scalar, estimate.snapshot_passed)
        and _count(outputs["record_count"].scalar, estimate.record_count)
        and _count(outputs["pass_count"].scalar, estimate.pass_count)
        and _count(outputs["fail_count"].scalar, estimate.fail_count)
        and _count(outputs["not_run_count"].scalar, estimate.not_run_count)
    )


def _count(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
