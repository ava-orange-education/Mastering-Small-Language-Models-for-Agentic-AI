"""Thin Mode A handler for a metadata-only context authority gate."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import AUTHORITY_EXPERIMENT_ID
from utm_lab.estimates.context_authority_gate import (
    ContextAuthority,
    estimate_context_authority,
    evaluate_context_authority,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "decisions",
    "control_instruction_count",
    "instruction_ineligible_count",
    "evidence_only_count",
    "evidence_excluded_count",
)
_SUMMARY = "ordered context decisions and decision counts hold"
_FAIL = "the context authority gate failed validation"


class ContextAuthorityHandler:
    """Classify one fixture and check the ordered decision counts."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_context_authority(parameters)
        measured = evaluate_context_authority(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: ContextAuthority,
    measured: ContextAuthority,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != AUTHORITY_EXPERIMENT_ID:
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


def _properties_hold(estimate: ContextAuthority, measured: ContextAuthority) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
