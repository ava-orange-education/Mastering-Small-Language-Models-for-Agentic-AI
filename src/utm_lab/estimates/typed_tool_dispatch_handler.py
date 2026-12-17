"""Thin Mode A handler for typed tool dispatch."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import DISPATCH_EXPERIMENT_ID
from utm_lab.estimates.typed_tool_dispatch import (
    _ADD,
    _ADMITTED,
    _AUTH_DENIED,
    _AUTHORIZATION_CODES,
    _DENIED,
    _EMAIL,
    _INVALID,
    _NOT_REACHED,
    _OUTCOME_CODES,
    _TOOL_CODES,
    _UNKNOWN,
    _VALID,
    _VALIDATION_CODES,
    _VALIDATION_INVALID,
    _VERIFIED,
    TypedToolDispatchResult,
    estimate_typed_tool_dispatch,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "tool_code",
    "outcome",
    "validation_state",
    "authorization_state",
    "dispatch_count",
)
_SUMMARY = (
    "tool-resolution consistency, argument validation, host authorization, "
    "actual dispatch counts, outcome precedence, and observation presence hold"
)


class TypedToolDispatchHandler:
    """Dispatch one admitted call and check the stage evidence."""

    def __init__(self) -> None:
        self.calls = 0
        self.mock_calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_typed_tool_dispatch(context.resolved_request.parameters)
        self.mock_calls += estimate.mock_invocations
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: TypedToolDispatchResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != DISPATCH_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else "the tool outputs failed validation",
                    reason=None if complete else "the tool outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: TypedToolDispatchResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.outcome not in _OUTCOME_CODES:
        return False
    if estimate.mock_invocations != estimate.dispatch_count:
        return False
    if not _precedence(estimate):
        return False
    return _outputs_match(estimate)


def _precedence(estimate: TypedToolDispatchResult) -> bool:
    if estimate.tool_name not in {_ADD, _EMAIL}:
        return (
            estimate.outcome == _UNKNOWN
            and estimate.validation_state == _NOT_REACHED
            and estimate.authorization_state == _NOT_REACHED
            and estimate.dispatch_count == 0
            and estimate.observation is None
            and estimate.dispatched_arguments == ()
        )
    valid = _schema_valid(estimate)
    if not valid:
        return (
            estimate.outcome == _INVALID
            and estimate.validation_state == _VALIDATION_INVALID
            and estimate.authorization_state == _NOT_REACHED
            and estimate.dispatch_count == 0
            and estimate.observation is None
        )
    if estimate.tool_name == _EMAIL:
        return (
            estimate.outcome == _DENIED
            and estimate.validation_state == _VALID
            and estimate.authorization_state == _AUTH_DENIED
            and estimate.dispatch_count == 0
            and estimate.observation is None
            and estimate.dispatched_arguments == ()
        )
    values = _restored(estimate)
    expected = values["a"] + values["b"]
    return (
        estimate.outcome == _VERIFIED
        and estimate.validation_state == _VALID
        and estimate.authorization_state == _ADMITTED
        and estimate.dispatch_count == 1
        and estimate.observation == expected
        and dict(estimate.dispatched_arguments) == values
    )


def _schema_valid(estimate: TypedToolDispatchResult) -> bool:
    values = _restored(estimate)
    if len(values) != len(estimate.argument_keys):
        return False
    if estimate.tool_name == _ADD:
        return set(values) == {"a", "b"} and all(type(item) is int for item in values.values())
    if estimate.tool_name == _EMAIL:
        required = {"to", "subject", "body"}
        return set(values) == required and all(
            type(item) is str and item != "" for item in values.values()
        )
    return False


def _restored(estimate: TypedToolDispatchResult) -> dict[str, int | bool | str]:
    restored: dict[str, int | bool | str] = {}
    rows = zip(
        estimate.argument_keys,
        estimate.argument_tags,
        estimate.argument_literals,
        strict=True,
    )
    for key, tag, literal in rows:
        if tag == "int":
            restored[key] = int(literal)
        elif tag == "bool":
            restored[key] = literal == "true"
        else:
            restored[key] = literal
    return restored


def _outputs_match(estimate: TypedToolDispatchResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    matched = (
        _scalar(outputs["tool_code"].scalar, _TOOL_CODES.get(estimate.tool_name, 0))
        and _scalar(outputs["outcome"].scalar, _OUTCOME_CODES[estimate.outcome])
        and _scalar(outputs["validation_state"].scalar, _VALIDATION_CODES[estimate.validation_state])
        and _scalar(
            outputs["authorization_state"].scalar,
            _AUTHORIZATION_CODES[estimate.authorization_state],
        )
        and _scalar(outputs["dispatch_count"].scalar, estimate.dispatch_count)
    )
    if not matched:
        return False
    observation = outputs.get("observation")
    if estimate.observation is None:
        return observation is None
    return observation is not None and _scalar(observation.scalar, estimate.observation)


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
