"""Thin Mode A handler for a simulated canary promotion."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import CANARY_EXPERIMENT_ID
from utm_lab.estimates.canary_promotion_simulation import (
    CanaryPromotion,
    estimate_canary_promotion,
    evaluate_canary_promotion,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = ("evaluated_count", "blocking_stage", "decision")
_SUMMARY = "ordered stages, the blocking stage, and the simulated decision hold"
_FAIL = "the canary promotion simulation failed validation"


class CanaryPromotionHandler:
    """Simulate one canary prefix and check the ordered decision."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_canary_promotion(parameters)
        measured = evaluate_canary_promotion(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: CanaryPromotion,
    measured: CanaryPromotion,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != CANARY_EXPERIMENT_ID:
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
                    expected_summary=_SUMMARY,
                    actual_summary=_SUMMARY if complete else _FAIL,
                    evidence_reference=estimate.evidence if complete else None,
                    reason=None if complete else _FAIL,
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: CanaryPromotion, measured: CanaryPromotion) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate.evaluated_stages != measured.evaluated_stages:
        return False
    if estimate.blocking_stage != measured.blocking_stage or estimate.decision != measured.decision:
        return False
    if estimate.selected_build != measured.selected_build or estimate.evidence != measured.evidence:
        return False
    return _outputs_match(estimate)


def _outputs_match(estimate: CanaryPromotion) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    blocking = 0 if estimate.blocking_stage == "" else _stage_code(estimate.blocking_stage)
    return (
        _count(outputs["evaluated_count"].scalar, len(estimate.evaluated_stages))
        and _count(outputs["blocking_stage"].scalar, blocking)
        and _count(outputs["decision"].scalar, estimate.decision_code)
    )


def _stage_code(stage: str) -> int:
    names = (
        "validate_data",
        "test_code",
        "evaluate_model",
        "build_artifact",
        "validate_final_build",
        "authorize_canary",
        "deploy_canary",
        "verify_canary",
    )
    return names.index(stage) + 1


def _count(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
