"""Thin Mode A handler for grouped quantization storage estimates."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import STORAGE_EXPERIMENT_ID
from utm_lab.estimates.grouped_quantization_storage import (
    GroupedStorageResult,
    StorageLayout,
    _ceil_bytes,
    estimate_grouped_quantization_storage,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_TOLERANCE = 1e-12
_REQUIRED_OUTPUTS = (
    "weight_count",
    "groups_per_row",
    "group_count",
    "ideal_payload_bytes",
    "baseline_bytes",
    "short_padded_code_slots",
    "short_payload_bytes",
    "short_metadata_bytes",
    "short_total_bytes",
    "short_signed_byte_savings",
    "short_baseline_to_estimate_ratio",
    "padded_padded_code_slots",
    "padded_payload_bytes",
    "padded_metadata_bytes",
    "padded_total_bytes",
    "padded_signed_byte_savings",
    "padded_baseline_to_estimate_ratio",
)


class GroupedQuantizationStorageHandler:
    """Estimate both byte layouts and check the integer accounting."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_grouped_quantization_storage(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: GroupedStorageResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "logical counts, payload, metadata, padded slots, totals, signed savings, "
        "and finite ratios agree"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != STORAGE_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the storage outputs failed validation",
                    reason=None if complete else "the storage outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: GroupedStorageResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    weights = estimate.rows * estimate.cols
    full_groups, tail = divmod(estimate.cols, estimate.group_width)
    groups_per_row = full_groups + int(tail > 0)
    group_count = estimate.rows * groups_per_row
    if (estimate.weight_count, estimate.groups_per_row, estimate.group_count) != (
        weights,
        groups_per_row,
        group_count,
    ):
        return False
    if estimate.ideal_payload_bytes != _ceil_bytes(weights * estimate.bits):
        return False
    if estimate.baseline_bytes != weights * estimate.baseline_bytes_per_weight:
        return False
    metadata = group_count * (estimate.scale_bytes + estimate.zero_point_bytes)
    short_payload = estimate.rows * (
        full_groups * _ceil_bytes(estimate.group_width * estimate.bits)
        + (_ceil_bytes(tail * estimate.bits) if tail else 0)
    )
    padded_payload = group_count * _ceil_bytes(estimate.group_width * estimate.bits)
    if not _layout_holds(
        estimate.short_tail,
        slots=0,
        payload=short_payload,
        metadata=metadata,
        baseline=estimate.baseline_bytes,
    ):
        return False
    return _layout_holds(
        estimate.padded_tail,
        slots=group_count * estimate.group_width - weights,
        payload=padded_payload,
        metadata=metadata,
        baseline=estimate.baseline_bytes,
    ) and _outputs_match(estimate)


def _layout_holds(
    layout: StorageLayout,
    *,
    slots: int,
    payload: int,
    metadata: int,
    baseline: int,
) -> bool:
    total = payload + metadata
    ratio = baseline / total
    return (
        layout.padded_code_slots == slots
        and layout.payload_bytes == payload
        and layout.metadata_bytes == metadata
        and layout.total_bytes == total
        and layout.signed_byte_savings == baseline - total
        and math.isfinite(layout.baseline_to_estimate_ratio)
        and math.isclose(layout.baseline_to_estimate_ratio, ratio, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)
    )


def _outputs_match(estimate: GroupedStorageResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    expected = {
        "weight_count": estimate.weight_count,
        "groups_per_row": estimate.groups_per_row,
        "group_count": estimate.group_count,
        "ideal_payload_bytes": estimate.ideal_payload_bytes,
        "baseline_bytes": estimate.baseline_bytes,
        "short_padded_code_slots": estimate.short_tail.padded_code_slots,
        "short_payload_bytes": estimate.short_tail.payload_bytes,
        "short_metadata_bytes": estimate.short_tail.metadata_bytes,
        "short_total_bytes": estimate.short_tail.total_bytes,
        "short_signed_byte_savings": estimate.short_tail.signed_byte_savings,
        "short_baseline_to_estimate_ratio": estimate.short_tail.baseline_to_estimate_ratio,
        "padded_padded_code_slots": estimate.padded_tail.padded_code_slots,
        "padded_payload_bytes": estimate.padded_tail.payload_bytes,
        "padded_metadata_bytes": estimate.padded_tail.metadata_bytes,
        "padded_total_bytes": estimate.padded_tail.total_bytes,
        "padded_signed_byte_savings": estimate.padded_tail.signed_byte_savings,
        "padded_baseline_to_estimate_ratio": estimate.padded_tail.baseline_to_estimate_ratio,
    }
    for output_id, value in expected.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.state != "finite" or scalar.value != value:
            return False
    return True
