"""Thin Mode A handler for the team latency proxy."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import PROXY_EXPERIMENT_ID
from utm_lab.estimates.team_latency_proxy import (
    TeamLatency,
    estimate_team_latency,
    evaluate_team_latency,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "agent_count",
    "communication_count",
    "max_processing_ms",
    "communication_sum_ms",
    "team_latency_ms",
    "agents",
    "communications",
)
_SUMMARY = "the overlapping processing maximum and serialized communication sum hold"
_FAIL = "the team latency proxy failed validation"


class TeamLatencyHandler:
    """Add one supplied accounting fixture and check its ordered rows."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_team_latency(parameters)
        measured = evaluate_team_latency(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: TeamLatency, measured: TeamLatency) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != PROXY_EXPERIMENT_ID:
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


def _properties_hold(estimate: TeamLatency, measured: TeamLatency) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
