"""Thin Mode A handler for token-row LayerNorm and RMSNorm."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import NORMALIZATION_EXPERIMENT_ID
from utm_lab.estimates.token_normalization import (
    TokenNormalizationResult,
    estimate_token_normalization,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = ("normalized", "token_count", "model_dimension", "epsilon")
_LAYER_OUTPUTS = ("layer_mean", "layer_variance", "layer_denominator")
_RMS_OUTPUTS = ("rms_mean_square", "rms_denominator")


class TokenNormalizationHandler:
    """Map one admitted normalization request onto the reference calculation."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_token_normalization(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: TokenNormalizationResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = "finite normalized rows, variant statistics, and positive denominators are present"
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != NORMALIZATION_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the normalization outputs failed validation",
                    reason=None if complete else "the normalization outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: TokenNormalizationResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    token_count = estimate.token_count
    width = estimate.model_dimension
    if len(estimate.output) != token_count:
        return False
    if any(len(row) != width or any(not math.isfinite(value) for value in row) for row in estimate.output):
        return False
    if len(estimate.denominators) != token_count or any(not math.isfinite(value) or value <= 0.0 for value in estimate.denominators):
        return False
    if estimate.variant == "layer_norm":
        statistics = (estimate.means, estimate.variances)
        return (
            all(output_id in present for output_id in _LAYER_OUTPUTS)
            and all(output_id not in present for output_id in _RMS_OUTPUTS)
            and all(len(values) == token_count and all(math.isfinite(value) for value in values) for values in statistics)
        )
    return (
        all(output_id in present for output_id in _RMS_OUTPUTS)
        and all(output_id not in present for output_id in _LAYER_OUTPUTS)
        and len(estimate.mean_squares) == token_count
        and all(math.isfinite(value) for value in estimate.mean_squares)
    )
