"""Thin Mode A handler for full-sequence and run-local KV-cache attention."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import KV_PARITY_EXPERIMENT_ID
from utm_lab.estimates.kv_cache_attention import (
    KvCacheAttentionResult,
    estimate_kv_cache_attention,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "full_output",
    "cached_output",
    "full_weights",
    "causal_permissions",
    "cache_lengths",
    "projection_rows",
    "max_abs_difference",
    "token_count",
    "prefix_length",
    "model_dimension",
    "key_dimension",
    "value_dimension",
)


class KvCacheAttentionHandler:
    """Map one admitted comparison onto a fresh run-local cache."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_kv_cache_attention(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: KvCacheAttentionResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = all(output_id in present for output_id in _REQUIRED_OUTPUTS) and _properties_hold(estimate)
    summary = "finite attention outputs, causal weights, cache lengths, and projection rows are present"
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != KV_PARITY_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the KV-cache attention outputs failed validation",
                    reason=None if complete else "the KV-cache attention outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: KvCacheAttentionResult) -> bool:
    token_count = estimate.token_count
    if not _matrix(estimate.full_output, token_count, estimate.value_dimension):
        return False
    if not _matrix(estimate.cached_output, token_count, estimate.value_dimension):
        return False
    if not math.isfinite(estimate.max_abs_difference) or estimate.max_abs_difference < 0.0:
        return False
    observed = max(
        abs(left - right)
        for full_row, cached_row in zip(estimate.full_output, estimate.cached_output, strict=True)
        for left, right in zip(full_row, cached_row, strict=True)
    )
    if observed != estimate.max_abs_difference:
        return False
    if not _causal(estimate.full_weights, estimate.causal_permissions, token_count):
        return False
    if estimate.cache_lengths != tuple(range(estimate.prefix_length, token_count + 1)):
        return False
    return _projections(estimate)


def _matrix(rows: tuple[tuple[float, ...], ...], height: int, width: int) -> bool:
    if len(rows) != height:
        return False
    return all(len(row) == width and all(math.isfinite(value) for value in row) for row in rows)


def _causal(
    weights: tuple[tuple[float, ...], ...],
    permissions: tuple[tuple[bool, ...], ...],
    token_count: int,
) -> bool:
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


def _projections(estimate: KvCacheAttentionResult) -> bool:
    token_count = estimate.token_count
    prefix = estimate.prefix_length
    full = [batch for batch in estimate.projection_batches if batch.path == "full"]
    cached = [batch for batch in estimate.projection_batches if batch.path == "cached"]
    if [batch.projection for batch in full] != ["q", "k", "v"]:
        return False
    if any(batch.token_indexes != tuple(range(token_count)) or len(batch.rows) != token_count for batch in full):
        return False
    expected = ["q", "k", "v"] * (1 + token_count - prefix)
    if [batch.projection for batch in cached] != expected:
        return False
    cached_groups = [cached[index : index + 3] for index in range(0, len(cached), 3)]
    if any(batch.token_indexes != tuple(range(prefix)) or len(batch.rows) != prefix for batch in cached_groups[0]):
        return False
    for offset, group in enumerate(cached_groups[1:], start=prefix):
        if any(batch.token_indexes != (offset,) or len(batch.rows) != 1 for batch in group):
            return False
    return True
