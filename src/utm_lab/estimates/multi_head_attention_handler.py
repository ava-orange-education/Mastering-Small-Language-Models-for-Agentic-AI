"""Thin Mode A handler for multi-head causal self-attention."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import MULTI_HEAD_EXPERIMENT_ID
from utm_lab.estimates.multi_head_attention import (
    MultiHeadAttentionResult,
    estimate_multi_head_attention,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "concatenated_states",
    "attention_output",
    "head_feature_blocks",
    "token_count",
    "head_count",
    "model_dimension",
    "key_dimension",
    "value_dimension",
    "concatenated_dimension",
)


class MultiHeadAttentionHandler:
    """Map one admitted multi-head request onto the reference calculation."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_multi_head_attention(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: MultiHeadAttentionResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = all(output_id in present for output_id in _REQUIRED_OUTPUTS) and _properties_hold(estimate)
    summary = "finite concatenated states, finite projected output, and declared head order are present"
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != MULTI_HEAD_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the multi-head attention outputs failed validation",
                    reason=None if complete else "the multi-head attention outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: MultiHeadAttentionResult) -> bool:
    width = estimate.head_count * estimate.value_dimension
    if len(estimate.concatenated) != estimate.token_count or len(estimate.output) != estimate.token_count:
        return False
    if any(len(row) != width or any(not _finite(value) for value in row) for row in estimate.concatenated):
        return False
    if any(len(row) != estimate.model_dimension or any(not _finite(value) for value in row) for row in estimate.output):
        return False
    if len(estimate.feature_blocks) != estimate.head_count:
        return False
    for index, (head_index, start, stop) in enumerate(estimate.feature_blocks):
        if head_index != index or start != index * estimate.value_dimension:
            return False
        if stop != (index + 1) * estimate.value_dimension:
            return False
    return True


def _finite(value: float) -> bool:
    return math.isfinite(value)
