"""Thin Mode A handler for synthetic host and device capacity."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import MEMORY_EXPERIMENT_ID
from utm_lab.estimates.memory_domain_capacity import (
    MemoryDomain,
    estimate_memory_domain,
    evaluate_memory_domain,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "decision",
    "sequence_limit",
    "host_fixed_mib",
    "host_headroom_mib",
    "device_fixed_mib",
    "device_headroom_mib",
    "host_residual_mib",
    "device_residual_mib",
)
_SUMMARY = "domain headroom, sequence limit, and residual MiB hold"
_FAIL = "the memory domain capacity diagnostic failed validation"


class MemoryDomainHandler:
    """Account for both synthetic budgets and check the shared limit."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_memory_domain(parameters)
        measured = evaluate_memory_domain(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: MemoryDomain,
    measured: MemoryDomain,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != MEMORY_EXPERIMENT_ID:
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


def _properties_hold(estimate: MemoryDomain, measured: MemoryDomain) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
