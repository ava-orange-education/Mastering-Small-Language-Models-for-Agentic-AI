"""Thin Mode A handler for the GQA and sliding-window comparison."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import GQA_EXPERIMENT_ID
from utm_lab.estimates.gqa_swa import estimate_gqa_swa
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "full_mha_payload_bytes",
    "full_mha_payload_mib",
    "full_mha_causal_pairs",
    "full_gqa_payload_bytes",
    "full_gqa_payload_mib",
    "full_gqa_causal_pairs",
    "windowed_gqa_payload_bytes",
    "windowed_gqa_payload_mib",
    "windowed_gqa_causal_pairs",
)


class GqaSwaHandler:
    """Map one admitted comparison request onto the analytical estimator."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_gqa_swa(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate.outputs))


def _passed_checks(outputs: tuple[object, ...]) -> tuple[CheckEvidence, ...]:
    present = {getattr(output, "output_id", None) for output in outputs}
    complete = all(output_id in present for output_id in _REQUIRED_OUTPUTS)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != GQA_EXPERIMENT_ID:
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
                    expected_summary="the three analytical attention scenarios are present",
                    actual_summary="the three analytical attention scenarios are present"
                    if complete
                    else "an attention scenario output is missing",
                    reason=None if complete else "an attention scenario output is missing",
                )
            )
    return tuple(evidence)
