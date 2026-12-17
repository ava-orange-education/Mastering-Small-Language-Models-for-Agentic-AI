"""Thin Mode A handler for the pre-norm transformer cell."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import CELL_EXPERIMENT_ID
from utm_lab.estimates.transformer_cell import PreNormCellResult, estimate_pre_norm_cell
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "ln1_normalized",
    "ln1_statistics",
    "attention_output",
    "head_weights",
    "causal_permissions",
    "attention_residual",
    "ln2_normalized",
    "ln2_statistics",
    "ffn_preactivation",
    "ffn_activation",
    "ffn_output",
    "cell_output",
    "token_count",
    "head_count",
    "model_dimension",
    "key_dimension",
    "value_dimension",
    "hidden_dimension",
)


class PreNormCellHandler:
    """Map one admitted pre-norm cell onto the reference calculation."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_pre_norm_cell(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: PreNormCellResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = all(output_id in present for output_id in _REQUIRED_OUTPUTS) and _properties_hold(estimate)
    summary = "finite stage outputs, causal permissions, and causal weights are present"
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != CELL_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the pre-norm cell outputs failed validation",
                    reason=None if complete else "the pre-norm cell outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: PreNormCellResult) -> bool:
    token_count = estimate.token_count
    model_dimension = estimate.model_dimension
    if estimate.head_count != len(estimate.head_weights) or estimate.head_count != len(estimate.causal_permissions):
        return False
    matrices = (
        estimate.ln1,
        estimate.attention_output,
        estimate.attention_residual,
        estimate.ln2,
        estimate.ffn_output,
        estimate.cell_output,
    )
    if any(not _dense(matrix, token_count, model_dimension) for matrix in matrices):
        return False
    if not _dense(estimate.preactivation, token_count, estimate.hidden_dimension):
        return False
    if not _dense(estimate.activation, token_count, estimate.hidden_dimension):
        return False
    if len(estimate.ln1_statistics) != token_count or len(estimate.ln2_statistics) != token_count:
        return False
    if any(len(row) != 3 or any(not math.isfinite(value) for value in row) for row in estimate.ln1_statistics):
        return False
    if any(len(row) != 3 or any(not math.isfinite(value) for value in row) for row in estimate.ln2_statistics):
        return False
    for preactivation, activation in zip(estimate.preactivation, estimate.activation, strict=True):
        if any(activation[index] != max(0.0, value) for index, value in enumerate(preactivation)):
            return False
    return _causal(estimate)


def _dense(matrix: tuple[tuple[float, ...], ...], rows: int, columns: int) -> bool:
    if len(matrix) != rows:
        return False
    return all(len(row) == columns and all(math.isfinite(value) for value in row) for row in matrix)


def _causal(estimate: PreNormCellResult) -> bool:
    token_count = estimate.token_count
    for weights, permissions in zip(estimate.head_weights, estimate.causal_permissions, strict=True):
        if len(weights) != token_count or len(permissions) != token_count:
            return False
        for query, (weight_row, permission_row) in enumerate(zip(weights, permissions, strict=True)):
            if len(weight_row) != token_count or len(permission_row) != token_count:
                return False
            for key, (weight, permitted) in enumerate(zip(weight_row, permission_row, strict=True)):
                if permitted != (key <= query) or not math.isfinite(weight):
                    return False
                if not permitted and weight != 0.0:
                    return False
    return True
