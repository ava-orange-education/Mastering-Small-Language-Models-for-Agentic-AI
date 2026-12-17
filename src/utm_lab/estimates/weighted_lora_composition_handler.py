"""Thin Mode A handler for weighted two-adapter LoRA composition."""

import math
from collections.abc import Sequence

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import WEIGHTED_EXPERIMENT_ID
from utm_lab.estimates.weighted_lora_composition import (
    WeightedLoraResult,
    _compose,
    estimate_weighted_lora_composition,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_TOLERANCE = 1e-12
_REQUIRED_OUTPUTS = (
    "scale_1",
    "scale_2",
    "rank_1",
    "rank_2",
    "combined_factor_width",
    "rank_bound",
    "delta_1",
    "delta_2",
    "delta_w",
    "delta_concat",
    "w_merged",
    "y_base",
    "y_adapter_1",
    "y_adapter_2",
    "y_unmerged",
    "y_merged",
)


class WeightedLoraCompositionHandler:
    """Compose two LoRA adapters and check both update representations."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_weighted_lora_composition(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: WeightedLoraResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "shapes, finite values, combined-update equivalence, forward-path agreement, "
        "and the theoretical rank bound hold"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != WEIGHTED_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the weighted LoRA outputs failed validation",
                    reason=None if complete else "the weighted LoRA outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: WeightedLoraResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    d_out = len(estimate.w0)
    d_in = len(estimate.w0[0])
    batch = len(estimate.inputs)
    combined = estimate.rank_1 + estimate.rank_2
    if estimate.combined_factor_width != combined:
        return False
    if estimate.rank_bound != min(d_in, d_out, combined):
        return False
    if not _shapes_hold(estimate, batch, d_in, d_out):
        return False
    composed = _compose(
        estimate.w0,
        estimate.inputs,
        estimate.factor_a1,
        estimate.factor_b1,
        estimate.factor_a2,
        estimate.factor_b2,
        estimate.alpha_1,
        estimate.alpha_2,
        estimate.coefficient_1,
        estimate.coefficient_2,
        estimate.rank_1,
        estimate.rank_2,
    )
    if not _close(estimate.scale_1, composed[0]) or not _close(estimate.scale_2, composed[1]):
        return False
    stored = (
        estimate.delta_1,
        estimate.delta_2,
        estimate.delta_w,
        estimate.delta_concat,
        estimate.w_merged,
        estimate.y_base,
        estimate.y_adapter_1,
        estimate.y_adapter_2,
        estimate.y_unmerged,
        estimate.y_merged,
    )
    if any(not _rows_close(left, right) for left, right in zip(stored, composed[2:], strict=True)):
        return False
    if not _rows_close(estimate.delta_w, estimate.delta_concat):
        return False
    if not _rows_close(estimate.y_unmerged, estimate.y_merged):
        return False
    return _outputs_match(estimate)


def _shapes_hold(estimate: WeightedLoraResult, batch: int, d_in: int, d_out: int) -> bool:
    weights = (
        estimate.delta_1,
        estimate.delta_2,
        estimate.delta_w,
        estimate.delta_concat,
        estimate.w_merged,
    )
    outputs = (
        estimate.y_base,
        estimate.y_adapter_1,
        estimate.y_adapter_2,
        estimate.y_unmerged,
        estimate.y_merged,
    )
    if any(len(matrix) != d_out or any(len(row) != d_in for row in matrix) for matrix in weights):
        return False
    if any(len(matrix) != batch or any(len(row) != d_out for row in matrix) for matrix in outputs):
        return False
    if len(estimate.factor_a1) != estimate.rank_1 or len(estimate.factor_a2) != estimate.rank_2:
        return False
    values = [estimate.scale_1, estimate.scale_2, estimate.alpha_1, estimate.alpha_2]
    values.extend((estimate.coefficient_1, estimate.coefficient_2))
    values.extend(value for matrix in (*weights, *outputs) for row in matrix for value in row)
    return all(math.isfinite(value) for value in values)


def _rows_close(left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]) -> bool:
    if len(left) != len(right):
        return False
    return all(
        len(first) == len(second) and all(_close(item, other) for item, other in zip(first, second, strict=True))
        for first, second in zip(left, right, strict=True)
    )


def _outputs_match(estimate: WeightedLoraResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    pairs = (
        ("scale_1", estimate.scale_1),
        ("scale_2", estimate.scale_2),
    )
    counts = (
        ("rank_1", estimate.rank_1),
        ("rank_2", estimate.rank_2),
        ("combined_factor_width", estimate.combined_factor_width),
        ("rank_bound", estimate.rank_bound),
    )
    for key, value in counts:
        scalar = outputs[key].scalar
        if scalar is None or scalar.value != value:
            return False
    for key, value in pairs:
        scalar = outputs[key].scalar
        if scalar is None or not _close(float(scalar.value or 0.0), value):
            return False
    matrices = (
        ("delta_1", estimate.delta_1),
        ("delta_2", estimate.delta_2),
        ("delta_w", estimate.delta_w),
        ("delta_concat", estimate.delta_concat),
        ("w_merged", estimate.w_merged),
        ("y_base", estimate.y_base),
        ("y_adapter_1", estimate.y_adapter_1),
        ("y_adapter_2", estimate.y_adapter_2),
        ("y_unmerged", estimate.y_unmerged),
        ("y_merged", estimate.y_merged),
    )
    return all(_table_matches(outputs[key], matrix) for key, matrix in matrices)


def _table_matches(output: object, matrix: Sequence[Sequence[float]]) -> bool:
    table = output.table  # type: ignore[attr-defined]
    if table is None:
        return False
    expected = tuple(
        (row_index, column_index, float(item))
        for row_index, row in enumerate(matrix)
        for column_index, item in enumerate(row)
    )
    actual = tuple((row[0].value, row[1].value, row[2].value) for row in table.rows)
    return actual == expected


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)
