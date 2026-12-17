"""Thin Mode A handler for RoPE geometry and relative-position scores."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import ROPE_EXPERIMENT_ID
from utm_lab.estimates.rope_geometry import RopeGeometryResult, estimate_rope_geometry
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "rotated_query",
    "rotated_key",
    "frequencies",
    "position_offset",
    "absolute_position_score",
    "relative_position_score",
    "vector_width",
    "frequency_count",
)


class RopeGeometryHandler:
    """Map one admitted RoPE request onto the reference calculation."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_rope_geometry(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: RopeGeometryResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = all(output_id in present for output_id in _REQUIRED_OUTPUTS) and _properties_hold(estimate)
    summary = "finite rotated vectors, the frequency schedule, the signed offset, and both scores are present"
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != ROPE_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the RoPE outputs failed validation",
                    reason=None if complete else "the RoPE outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: RopeGeometryResult) -> bool:
    width = estimate.vector_width
    if len(estimate.rotated_query) != width or len(estimate.rotated_key) != width:
        return False
    if len(estimate.frequencies) != width // 2:
        return False
    if estimate.position_offset != estimate.key_position - estimate.query_position:
        return False
    values = (
        *estimate.rotated_query,
        *estimate.rotated_key,
        *estimate.frequencies,
        estimate.absolute_position_score,
        estimate.relative_position_score,
    )
    return all(math.isfinite(value) for value in values)
