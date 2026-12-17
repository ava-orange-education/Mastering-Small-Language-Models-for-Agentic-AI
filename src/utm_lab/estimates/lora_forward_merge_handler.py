"""Thin Mode A handler for LoRA forward and merge equivalence."""

import math
from collections.abc import Sequence

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import LORA_EXPERIMENT_ID
from utm_lab.estimates.lora_forward_merge import (
    LoraForwardResult,
    _forward,
    estimate_lora_forward_merge,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_TOLERANCE = 1e-12
_REQUIRED_OUTPUTS = (
    "rank",
    "scale",
    "dense_count",
    "adapter_count",
    "delta_w",
    "w_merged",
    "y_base",
    "y_adapter",
    "y_unmerged",
    "y_merged",
)


class LoraForwardMergeHandler:
    """Evaluate both LoRA paths and check merge agreement."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_lora_forward_merge(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: LoraForwardResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "shapes, finite values, exact scalar counts, merged-weight consistency, "
        "and forward-path agreement hold"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != LORA_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the LoRA outputs failed validation",
                    reason=None if complete else "the LoRA outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: LoraForwardResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    d_out = len(estimate.w0)
    d_in = len(estimate.w0[0])
    batch = len(estimate.inputs)
    if estimate.rank != len(estimate.factor_a) or estimate.rank < 1:
        return False
    if estimate.dense_count != d_out * d_in:
        return False
    if estimate.adapter_count != estimate.rank * (d_in + d_out):
        return False
    if not _shapes_hold(estimate, batch, d_in, d_out):
        return False
    scale, delta_w, w_merged, y_base, y_adapter, y_unmerged, y_merged = _forward(
        estimate.w0,
        estimate.factor_a,
        estimate.factor_b,
        estimate.inputs,
        estimate.alpha,
        estimate.rank,
    )
    if not _close(estimate.scale, scale):
        return False
    if not _rows_close(estimate.delta_w, delta_w) or not _rows_close(estimate.w_merged, w_merged):
        return False
    if not _rows_close(estimate.y_base, y_base) or not _rows_close(estimate.y_adapter, y_adapter):
        return False
    if not _rows_close(estimate.y_unmerged, y_unmerged) or not _rows_close(estimate.y_merged, y_merged):
        return False
    if not _rows_close(estimate.y_unmerged, estimate.y_merged):
        return False
    if not _rows_close(estimate.w_merged, _sum(estimate.w0, estimate.delta_w)):
        return False
    return _outputs_match(estimate)


def _shapes_hold(estimate: LoraForwardResult, batch: int, d_in: int, d_out: int) -> bool:
    weights = (estimate.delta_w, estimate.w_merged)
    outputs = (estimate.y_base, estimate.y_adapter, estimate.y_unmerged, estimate.y_merged)
    if any(len(matrix) != d_out or any(len(row) != d_in for row in matrix) for matrix in weights):
        return False
    if any(len(matrix) != batch or any(len(row) != d_out for row in matrix) for matrix in outputs):
        return False
    values = [estimate.scale, estimate.alpha]
    values.extend(value for matrix in (*weights, *outputs) for row in matrix for value in row)
    return all(math.isfinite(value) for value in values)


def _sum(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(item + other for item, other in zip(row, extra, strict=True))
        for row, extra in zip(left, right, strict=True)
    )


def _rows_close(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> bool:
    if len(left) != len(right):
        return False
    return all(
        len(first) == len(second) and all(_close(item, other) for item, other in zip(first, second, strict=True))
        for first, second in zip(left, right, strict=True)
    )


def _outputs_match(estimate: LoraForwardResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    if any(outputs[key].scalar is None for key in ("rank", "scale", "dense_count", "adapter_count")):
        return False
    if outputs["rank"].scalar.value != estimate.rank:  # type: ignore[union-attr]
        return False
    if outputs["dense_count"].scalar.value != estimate.dense_count:  # type: ignore[union-attr]
        return False
    if outputs["adapter_count"].scalar.value != estimate.adapter_count:  # type: ignore[union-attr]
        return False
    if not _close(float(outputs["scale"].scalar.value or 0.0), estimate.scale):  # type: ignore[union-attr]
        return False
    return all(_table_matches(outputs[key], matrix) for key, matrix in (
        ("delta_w", estimate.delta_w),
        ("w_merged", estimate.w_merged),
        ("y_base", estimate.y_base),
        ("y_adapter", estimate.y_adapter),
        ("y_unmerged", estimate.y_unmerged),
        ("y_merged", estimate.y_merged),
    ))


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
