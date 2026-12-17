"""Thin Mode A handler for the redacted tool-step trace."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import REDACTED_EXPERIMENT_ID
from utm_lab.estimates.redacted_tool_step_trace import (
    _ADMITTED,
    _ARGUMENT,
    _ARGUMENT_CODES,
    _DISPATCHED,
    _ERROR,
    _EXECUTION,
    _EXECUTION_FAILED,
    _FAILED,
    _INVALID,
    _NONE,
    _NOT_RUN,
    _OBSERVATION,
    _OBSERVATION_VALUE,
    _OUTCOME_CODES,
    _REASON_CODES,
    _REJECTED,
    _REJECTED_STATUS,
    _RESULT,
    _STAGE_CODES,
    _STATUS_CODES,
    _VALIDATION,
    _VERIFIED_OUTCOME,
    _VERIFIED_STATUS,
    ARGUMENT_NAMES,
    REDACTION_MARKER,
    TOOL_NAME,
    RedactedToolStepResult,
    estimate_redacted_tool_step,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "tool_code",
    "arguments",
    "trace",
    "dispatch_count",
    "elapsed_ms",
    "outcome",
)
_SUMMARY = (
    "stage order, validation gating, actual dispatch counts, outcome consistency, "
    "exact elapsed-time arithmetic, complete argument redaction, and sanitized failure evidence hold"
)
_PROHIBITED = (
    "sentinel-acct-91f3",
    "sentinel-token-c4e8",
    "sentinel-obs-77ab",
    "sentinel-exc-raw-22d1",
)


class RedactedToolStepHandler:
    """Run one redacted trace and check the committed evidence."""

    def __init__(self) -> None:
        self.calls = 0
        self.mock_calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_redacted_tool_step(context.resolved_request.parameters)
        self.mock_calls += estimate.mock_invocations
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: RedactedToolStepResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != REDACTED_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the trace outputs failed validation",
                    reason=None if complete else "the trace outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: RedactedToolStepResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.tool_name != TOOL_NAME or estimate.mock_invocations != estimate.dispatch_count:
        return False
    if estimate.elapsed_ms != estimate.end_ms - estimate.start_ms:
        return False
    if tuple(stage.stage for stage in estimate.stages) != (_VALIDATION, _EXECUTION, _RESULT):
        return False
    if not _redacted(estimate) or not _gated(estimate):
        return False
    return _outputs_match(estimate) and _sanitized(estimate)


def _redacted(estimate: RedactedToolStepResult) -> bool:
    names = tuple(item.name for item in estimate.arguments)
    values = tuple(item.value for item in estimate.arguments)
    return names == ARGUMENT_NAMES and values == (REDACTION_MARKER, REDACTION_MARKER)


def _gated(estimate: RedactedToolStepResult) -> bool:
    validation, execution, result = estimate.stages
    if estimate.outcome == _REJECTED:
        return (
            validation.status == _REJECTED_STATUS
            and validation.reason == _ARGUMENT
            and execution.status == _NOT_RUN
            and result.status == _NOT_RUN
            and estimate.execution_status == _NOT_RUN
            and estimate.dispatch_count == 0
            and estimate.observation is None
            and estimate.reason == _ARGUMENT
        )
    if validation.status != _ADMITTED or estimate.dispatch_count != 1:
        return False
    if estimate.outcome == _VERIFIED_OUTCOME:
        return (
            execution.status == _DISPATCHED
            and result.status == _VERIFIED_STATUS
            and estimate.observation == _OBSERVATION_VALUE
            and estimate.reason == _NONE
        )
    if estimate.outcome == _ERROR:
        return (
            execution.status == _FAILED
            and execution.reason == _EXECUTION_FAILED
            and result.status == _NOT_RUN
            and estimate.observation is None
            and estimate.reason == _EXECUTION_FAILED
        )
    if estimate.outcome == _INVALID:
        return (
            execution.status == _DISPATCHED
            and result.status == _REJECTED_STATUS
            and result.reason == _OBSERVATION
            and estimate.observation is None
            and estimate.reason == _OBSERVATION
        )
    return False


def _outputs_match(estimate: RedactedToolStepResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    arguments = outputs["arguments"].table
    trace = outputs["trace"].table
    if arguments is None or trace is None or len(trace.rows) != 3:
        return False
    if len(arguments.rows) != len(estimate.arguments):
        return False
    for row, item in zip(arguments.rows, estimate.arguments, strict=True):
        if row[0].value != _ARGUMENT_CODES[item.name]:
            return False
        if row[1].state != "unavailable" or row[1].reason_code != REDACTION_MARKER or row[1].value is not None:
            return False
    for row, stage in zip(trace.rows, estimate.stages, strict=True):
        expected = (
            _STAGE_CODES[stage.stage],
            _STATUS_CODES[stage.status],
            _REASON_CODES[stage.reason],
        )
        if any(cell.value != value for cell, value in zip(row, expected, strict=True)):
            return False
    matched = (
        _scalar(outputs["tool_code"].scalar, 1)
        and _scalar(outputs["dispatch_count"].scalar, estimate.dispatch_count)
        and _scalar(outputs["elapsed_ms"].scalar, estimate.elapsed_ms)
        and _scalar(outputs["outcome"].scalar, _OUTCOME_CODES[estimate.outcome])
    )
    if not matched:
        return False
    observation = outputs.get("observation")
    if estimate.observation is None:
        return observation is None
    return observation is not None and _scalar(observation.scalar, estimate.observation)


def _sanitized(estimate: RedactedToolStepResult) -> bool:
    text = estimate.model_dump_json()
    return all(secret not in text for secret in _PROHIBITED)


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
