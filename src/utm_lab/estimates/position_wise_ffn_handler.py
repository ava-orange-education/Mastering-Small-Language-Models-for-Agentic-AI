"""Thin Mode A handler for the position-wise ReLU feed-forward network."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import FFN_EXPERIMENT_ID
from utm_lab.estimates.position_wise_ffn import (
    PositionWiseFfnResult,
    estimate_position_wise_ffn,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "preactivation",
    "activation",
    "ffn_output",
    "token_count",
    "model_dimension",
    "hidden_dimension",
)


class PositionWiseFfnHandler:
    """Map one admitted feed-forward request onto the reference calculation."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_position_wise_ffn(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: PositionWiseFfnResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = all(output_id in present for output_id in _REQUIRED_OUTPUTS) and _properties_hold(estimate)
    summary = "finite preactivations, ReLU activations, and the signed projection are present"
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != FFN_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the feed-forward outputs failed validation",
                    reason=None if complete else "the feed-forward outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: PositionWiseFfnResult) -> bool:
    token_count = estimate.token_count
    if len(estimate.preactivation) != token_count or len(estimate.activation) != token_count:
        return False
    if len(estimate.output) != token_count:
        return False
    for preactivation, activation in zip(estimate.preactivation, estimate.activation, strict=True):
        if len(preactivation) != estimate.hidden_dimension or len(activation) != estimate.hidden_dimension:
            return False
        if any(not math.isfinite(value) for value in (*preactivation, *activation)):
            return False
        if any(activation[index] != (max(0.0, value)) for index, value in enumerate(preactivation)):
            return False
    return all(
        len(row) == estimate.model_dimension and all(math.isfinite(value) for value in row)
        for row in estimate.output
    )
