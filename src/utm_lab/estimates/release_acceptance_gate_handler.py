"""Thin Mode A handler for a synthetic release-acceptance gate."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import ACCEPTANCE_EXPERIMENT_ID
from utm_lab.estimates.release_acceptance_gate import (
    ReleaseAcceptance,
    estimate_release_acceptance,
    evaluate_release_acceptance,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "quality",
    "latency",
    "memory",
    "reliability",
    "cost",
    "policy",
    "failed_count",
    "decision",
)
_SUMMARY = "ordered gate evidence, failed gate ids, and the review decision hold"
_FAIL = "the release acceptance gate failed validation"
_GATE_CODE = {"pass": 1, "fail": 2}


class ReleaseAcceptanceHandler:
    """Evaluate one supplied candidate and record the ordered gate evidence."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_release_acceptance(parameters)
        measured = evaluate_release_acceptance(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: ReleaseAcceptance,
    measured: ReleaseAcceptance,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != ACCEPTANCE_EXPERIMENT_ID:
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


def _properties_hold(estimate: ReleaseAcceptance, measured: ReleaseAcceptance) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate.gates != measured.gates or estimate.failed_ids != measured.failed_ids:
        return False
    if estimate.decision != measured.decision or estimate.evidence != measured.evidence:
        return False
    if estimate.failed_count != measured.failed_count:
        return False
    return _outputs_match(estimate)


def _outputs_match(estimate: ReleaseAcceptance) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    coded = all(
        _count(outputs[name].scalar, _GATE_CODE[status])
        for name, status in zip(_REQUIRED[:6], estimate.gates, strict=True)
    )
    return (
        coded
        and _count(outputs["failed_count"].scalar, estimate.failed_count)
        and _count(outputs["decision"].scalar, estimate.decision_code)
    )


def _count(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
