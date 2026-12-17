"""Thin Mode A handler for one staged ETL simulation."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import ETL_EXPERIMENT_ID
from utm_lab.estimates.staged_etl_simulation import (
    StagedEtl,
    estimate_staged_etl,
    evaluate_staged_etl,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "status",
    "path",
    "final_check",
    "validated_count",
    "attempts",
    "committed_values",
    "failure_reason",
    "failed_step",
)
_SUMMARY = "ordered attempts, validation, and the commit or quarantine hold"
_FAIL = "the staged ETL simulation failed validation"


class StagedEtlHandler:
    """Stage one fixture and check its commit or quarantine."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_staged_etl(parameters)
        measured = evaluate_staged_etl(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: StagedEtl, measured: StagedEtl) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != ETL_EXPERIMENT_ID:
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


def _properties_hold(estimate: StagedEtl, measured: StagedEtl) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
