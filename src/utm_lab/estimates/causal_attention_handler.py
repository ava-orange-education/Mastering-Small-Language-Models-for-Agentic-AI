"""Thin Mode A handler for single-head causal self-attention."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import ATTENTION_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import (
    CausalAttentionResult,
    estimate_causal_attention,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "scaled_scores",
    "causal_mask",
    "attention_weights",
    "attention_output",
    "token_count",
    "model_dimension",
    "key_dimension",
    "value_dimension",
)


class CausalAttentionHandler:
    """Map one admitted attention request onto the reference calculation."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_causal_attention(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: CausalAttentionResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = all(output_id in present for output_id in _REQUIRED_OUTPUTS) and _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != ATTENTION_EXPERIMENT_ID:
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
                    expected_summary="finite causal scores, exact forbidden zeros, and normalized rows are present",
                    actual_summary="finite causal scores, exact forbidden zeros, and normalized rows are present"
                    if complete
                    else "the causal attention outputs failed validation",
                    reason=None if complete else "the causal attention outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: CausalAttentionResult) -> bool:
    token_count = estimate.token_count
    if len(estimate.scores) != token_count or len(estimate.mask) != token_count:
        return False
    if len(estimate.weights) != token_count or len(estimate.output) != token_count:
        return False
    if any(len(row) != estimate.value_dimension for row in estimate.output):
        return False
    for index, (scores, mask, weights) in enumerate(
        zip(estimate.scores, estimate.mask, estimate.weights, strict=True)
    ):
        if len(scores) != token_count or len(mask) != token_count or len(weights) != token_count:
            return False
        if any(not _finite(value) for value in (*scores, *weights)):
            return False
        if any(mask[column] is not (column <= index) for column in range(token_count)):
            return False
        if any(weight != 0.0 for column, weight in enumerate(weights) if not mask[column]):
            return False
        if abs(sum(weights) - 1.0) > 1e-12:
            return False
    return True


def _finite(value: float) -> bool:
    return math.isfinite(value)
