"""Thin Mode A handler for the bounded mock agent loop."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import MOCK_EXPERIMENT_ID
from utm_lab.estimates.mock_agent_loop import (
    _ADD,
    _ADD_RESULT,
    _LOOKUP,
    _LOOKUP_ADD_FIXTURE,
    _LOOKUP_ONLY_FIXTURE,
    _STOP_CODES,
    MockAgentResult,
    TraceStep,
    estimate_mock_agent_loop,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "goal_verified",
    "trace",
    "proposal_count",
    "dispatch_count",
    "remaining_budget",
    "stop_reason",
    "lookup_invocations",
    "add_invocations",
)


class MockAgentHandler:
    """Run one fresh mock loop and check the trace against the host rules."""

    def __init__(self) -> None:
        self.calls = 0
        self.tool_calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_mock_agent_loop(context.resolved_request.parameters)
        self.tool_calls += estimate.lookup_invocations + estimate.add_invocations
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: MockAgentResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "ordered trace integrity, actual dispatch counts, proposal accounting, "
        "budget conservation, admission decisions, independent goal verification, "
        "and stop-reason consistency hold"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != MOCK_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the mock agent outputs failed validation",
                    reason=None if complete else "the mock agent outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: MockAgentResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.stop_reason not in _STOP_CODES:
        return False
    if estimate.proposal_count != len(estimate.trace):
        return False
    if estimate.remaining_budget + estimate.dispatch_count != estimate.budget:
        return False
    if estimate.lookup_invocations + estimate.add_invocations != estimate.dispatch_count:
        return False
    if not _trace_holds(estimate):
        return False
    if _goal_from_trace(estimate.scenario, estimate.trace) is not estimate.goal_verified:
        return False
    return _stop_holds(estimate) and _outputs_match(estimate)


def _trace_holds(estimate: MockAgentResult) -> bool:
    dispatches = 0
    lookups = 0
    additions = 0
    for index, step in enumerate(estimate.trace, start=1):
        if step.proposal != index or step.tool not in {_LOOKUP, _ADD}:
            return False
        if step.admitted:
            if step.observation is None:
                return False
            dispatches += 1
            if step.tool == _LOOKUP:
                expected = (
                    _LOOKUP_ADD_FIXTURE
                    if estimate.scenario == "lookup_then_add"
                    else _LOOKUP_ONLY_FIXTURE
                )
                lookups += 1
            else:
                expected = _ADD_RESULT
                if step.observation != 2 + 2:
                    return False
                additions += 1
            if step.observation != expected:
                return False
        elif step.observation is not None:
            return False
        if step.dispatch_count != dispatches:
            return False
        if step.remaining_budget != estimate.budget - dispatches:
            return False
    if dispatches != estimate.dispatch_count:
        return False
    return lookups == estimate.lookup_invocations and additions == estimate.add_invocations


def _goal_from_trace(scenario: str, trace: tuple[TraceStep, ...]) -> bool:
    lookups = [step.observation for step in trace if step.admitted and step.tool == _LOOKUP]
    sums = [step.observation for step in trace if step.admitted and step.tool == _ADD]
    if scenario == "lookup_only":
        return lookups == [_LOOKUP_ONLY_FIXTURE] and sums == []
    return lookups == [_LOOKUP_ADD_FIXTURE] and sums == [_ADD_RESULT]


def _stop_holds(estimate: MockAgentResult) -> bool:
    denied = [step for step in estimate.trace if not step.admitted]
    if estimate.stop_reason == "goal_verified":
        return (
            estimate.goal_verified
            and denied == []
            and estimate.trace != ()
            and estimate.trace[-1].admitted
        )
    if estimate.stop_reason == "policy_denied":
        return (
            not estimate.goal_verified
            and len(denied) == 1
            and estimate.trace[-1] is denied[0]
            and denied[0].observation is None
        )
    if estimate.stop_reason == "step_limit":
        return not estimate.goal_verified and denied == [] and estimate.proposal_count == estimate.max_steps
    if estimate.stop_reason == "budget_exhausted":
        return (
            not estimate.goal_verified
            and denied == []
            and estimate.remaining_budget == 0
            and estimate.proposal_count < estimate.max_steps
        )
    return False


def _outputs_match(estimate: MockAgentResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    trace = outputs["trace"].table
    if trace is None or len(trace.rows) != len(estimate.trace):
        return False
    for row, step in zip(trace.rows, estimate.trace, strict=True):
        if row[0].value != step.proposal or row[1].value != (1 if step.tool == _LOOKUP else 2):
            return False
        if row[2].value != (1 if step.admitted else 0):
            return False
        if step.observation is None:
            if row[3].state != "unavailable" or row[3].value is not None:
                return False
        elif row[3].state != "finite" or row[3].value != step.observation:
            return False
        if row[4].value != step.dispatch_count or row[5].value != step.remaining_budget:
            return False
    return (
        _scalar(outputs["goal_verified"].scalar, 1 if estimate.goal_verified else 0)
        and _scalar(outputs["proposal_count"].scalar, estimate.proposal_count)
        and _scalar(outputs["dispatch_count"].scalar, estimate.dispatch_count)
        and _scalar(outputs["remaining_budget"].scalar, estimate.remaining_budget)
        and _scalar(outputs["stop_reason"].scalar, _STOP_CODES[estimate.stop_reason])
        and _scalar(outputs["lookup_invocations"].scalar, estimate.lookup_invocations)
        and _scalar(outputs["add_invocations"].scalar, estimate.add_invocations)
    )


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
