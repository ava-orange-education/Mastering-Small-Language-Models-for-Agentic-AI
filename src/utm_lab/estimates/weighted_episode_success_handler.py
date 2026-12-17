"""Thin Mode A handler for weighted episode success."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import EPISODE_SUCCESS_EXPERIMENT_ID
from utm_lab.estimates.weighted_episode_success import (
    EpisodeSuccess,
    estimate_episode_success,
    evaluate_episode_success,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "total",
    "full_count",
    "partial_count",
    "failed_count",
    "weighted_numerator",
    "weighted_denominator",
    "weighted_success",
    "full_success_rate",
    "violation_count",
    "compliant_full_count",
    "compliant_partial_count",
)
_SUMMARY = "weighted episode success and the separate compliance counts hold"
_FAIL = "the weighted episode success estimate failed validation"


class WeightedEpisodeHandler:
    """Score one supplied episode batch and check its compliance counts."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_episode_success(parameters)
        measured = evaluate_episode_success(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: EpisodeSuccess, measured: EpisodeSuccess) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != EPISODE_SUCCESS_EXPERIMENT_ID:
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


def _properties_hold(estimate: EpisodeSuccess, measured: EpisodeSuccess) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
