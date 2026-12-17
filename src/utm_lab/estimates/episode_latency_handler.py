"""Thin Mode A handler for sequential episode latency."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import LATENCY_EXPERIMENT_ID
from utm_lab.estimates.episode_latency import estimate_episode_latency
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "cumulative_inference_ms",
    "cumulative_tool_ms",
    "cumulative_retrieval_ms",
    "cumulative_other_ms",
    "episode_latency_ms",
)


class EpisodeLatencyHandler:
    """Map one admitted latency request onto the analytical estimator."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_episode_latency(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate.outputs))


def _passed_checks(outputs: tuple[object, ...]) -> tuple[CheckEvidence, ...]:
    present = {getattr(output, "output_id", None) for output in outputs}
    complete = all(output_id in present for output_id in _REQUIRED_OUTPUTS)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != LATENCY_EXPERIMENT_ID:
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
                    expected_summary="the analytical episode latency outputs are present",
                    actual_summary="the analytical episode latency outputs are present"
                    if complete
                    else "the episode latency outputs are missing",
                    reason=None if complete else "the episode latency outputs are missing",
                )
            )
    return tuple(evidence)
