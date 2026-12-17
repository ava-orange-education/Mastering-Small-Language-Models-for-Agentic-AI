"""Thin Mode A handler for the single-pair DPO loss diagnostic."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import DPO_EXPERIMENT_ID
from utm_lab.estimates.dpo_loss import (
    DpoLossResult,
    estimate_dpo_loss,
    stable_dpo_loss,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "preferred_policy_sum",
    "preferred_reference_sum",
    "dispreferred_policy_sum",
    "dispreferred_reference_sum",
    "preferred_relative",
    "dispreferred_relative",
    "delta",
    "z",
    "loss",
)
_TOLERANCE = 1e-12


class DpoLossHandler:
    """Evaluate one admitted pair and check sums, margins, and the loss."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_dpo_loss(context.resolved_request.parameters)
        return HandlerResult(
            outputs=estimate.outputs,
            checks=_passed_checks(estimate),
        )


def _passed_checks(estimate: DpoLossResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = "response sums, relative scores, signed margins, and a finite nonnegative loss agree"
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != DPO_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the DPO outputs failed validation",
                    reason=None if complete else "the DPO outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: DpoLossResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    values = (
        estimate.preferred_policy_sum,
        estimate.preferred_reference_sum,
        estimate.dispreferred_policy_sum,
        estimate.dispreferred_reference_sum,
        estimate.preferred_relative,
        estimate.dispreferred_relative,
        estimate.delta,
        estimate.z,
        estimate.loss,
    )
    if any(type(value) is not float or not math.isfinite(value) for value in values):
        return False
    if estimate.loss < 0.0:
        return False
    preferred = estimate.preferred_policy_sum - estimate.preferred_reference_sum
    dispreferred = estimate.dispreferred_policy_sum - estimate.dispreferred_reference_sum
    if not _close(estimate.preferred_relative, preferred):
        return False
    if not _close(estimate.dispreferred_relative, dispreferred):
        return False
    if not _close(estimate.delta, preferred - dispreferred):
        return False
    if not _close(estimate.z, estimate.beta * estimate.delta):
        return False
    if not _close(estimate.loss, stable_dpo_loss(estimate.z)):
        return False
    return _outputs_match(estimate)


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _outputs_match(estimate: DpoLossResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    expected = {
        "preferred_policy_sum": estimate.preferred_policy_sum,
        "preferred_reference_sum": estimate.preferred_reference_sum,
        "dispreferred_policy_sum": estimate.dispreferred_policy_sum,
        "dispreferred_reference_sum": estimate.dispreferred_reference_sum,
        "preferred_relative": estimate.preferred_relative,
        "dispreferred_relative": estimate.dispreferred_relative,
        "delta": estimate.delta,
        "z": estimate.z,
        "loss": estimate.loss,
    }
    for output_id, value in expected.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.state != "finite" or scalar.value != value:
            return False
    return True
