"""Thin Mode A handler for the latency-penalized episode score."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import PENALIZED_EXPERIMENT_ID
from utm_lab.estimates.latency_penalized_episode_score import (
    PenalizedEpisodeScore,
    estimate_penalized_score,
    evaluate_penalized_score,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "status",
    "qualities",
    "terms",
    "quality_sum",
    "normalized_penalty",
    "weighted_penalty",
    "numerator",
    "denominator",
    "diagnostic_score",
)
_SUMMARY = "the latency-penalized diagnostic score and admission status hold"
_FAIL = "the latency-penalized episode score failed validation"


class LatencyPenalizedHandler:
    """Score one supplied episode summary and check its unreduced ratio."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_penalized_score(parameters)
        measured = evaluate_penalized_score(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: PenalizedEpisodeScore,
    measured: PenalizedEpisodeScore,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != PENALIZED_EXPERIMENT_ID:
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


def _properties_hold(estimate: PenalizedEpisodeScore, measured: PenalizedEpisodeScore) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
