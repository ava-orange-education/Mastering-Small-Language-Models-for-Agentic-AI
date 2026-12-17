"""Bounded mock agent loop with host admission separate from the policy.

The policy proposes a fixture lookup first, then addition of 2 and 2 only when
that observation requests addition. The host checks tool membership, typed
arguments, permission, and affordability before any dispatch. Each dispatch
costs one budget unit. A denied proposal costs a step and no budget. Goal
verification reads the observations and stops before the next guards.

C08-W01 pp. 191-195, C08-M02 pp. 194-195, and Code 8.3.py pp. 202-203 are the
public references. Scenario controls, host admission, the step cap, and
independent goal verification are supplemental extensions.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import MOCK_EXPERIMENT_ID, MOCK_PARAMETER_KEYS

_LOOKUP = "lookup"
_ADD = "add"
_LOOKUP_ONLY_FIXTURE = 1
_LOOKUP_ADD_FIXTURE = 2
_ADDENDS = (2, 2)
_ADD_RESULT = 4
_TOOL_COST = 1
_MAX_STEPS = 4
_MAX_BUDGET = 4
_MAX_WORK = 13
_MAX_TRACE = 15
_MAX_SERIAL = 20
_TABLE_ROW_LIMIT = 64
_SCENARIOS = ("lookup_only", "lookup_then_add")
_STOP_CODES = {
    "goal_verified": 1,
    "policy_denied": 2,
    "step_limit": 3,
    "budget_exhausted": 4,
}
_TOOL_CODES = {_LOOKUP: 1, _ADD: 2}
_RECORDED_ASSUMPTIONS = (
    "C08-W01 pp. 191-195, C08-M02 pp. 194-195, and Code 8.3.py pp. 202-203 are the public references.",
    "Typed scenario controls, host admission, the step cap, and independent goal verification are supplemental extensions.",
    "The fixed tools are fixture lookup and typed addition of 2 and 2. Each dispatch costs one budget unit.",
    "Guards before a proposal are step_limit, then budget_exhausted. A denied proposal stops with policy_denied and no charge.",
    "Goal verification reads observations only. Success stops with goal_verified before the next guards.",
    "Lookup fixture codes are 1 and 2. The addition observation is 4. Stop codes are 1 goal_verified, 2 policy_denied, 3 step_limit, 4 budget_exhausted.",
    (
        "Bounds: step cap 4; budget cap 4; work 3*max_steps + budget at most 13; "
        "trace cells 2*max_steps + 3*budget at most 15; "
        "serialized cells 5*max_steps + budget at most 20."
    ),
)


class TraceStep(BaseModel):
    """One proposal, the host decision, and the counters after that proposal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal: StrictInt
    tool: StrictStr
    admitted: StrictBool
    observation: StrictInt | None = None
    dispatch_count: StrictInt
    remaining_budget: StrictInt


class MockAgentResult(BaseModel):
    """Goal check, ordered trace, counters, and exactly one stop reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario: StrictStr
    allow_add: StrictBool
    max_steps: StrictInt
    budget: StrictInt
    goal_verified: StrictBool
    trace: tuple[TraceStep, ...]
    proposal_count: StrictInt
    dispatch_count: StrictInt
    remaining_budget: StrictInt
    stop_reason: StrictStr
    lookup_invocations: StrictInt
    add_invocations: StrictInt
    outputs: tuple[OutputValue, ...]


def admit_tool(
    tool: str,
    arguments: tuple[Any, ...],
    *,
    allow_add: bool,
    remaining_budget: int,
) -> tuple[bool, str]:
    """Validate membership, argument types, permission, and affordability."""
    if tool not in {_LOOKUP, _ADD}:
        return False, "unknown_tool"
    if not _arguments_match(tool, arguments):
        return False, "malformed_arguments"
    if tool == _ADD and not allow_add:
        return False, "permission"
    if remaining_budget < _TOOL_COST:
        return False, "unaffordable"
    return True, "admitted"


def execute_tool(tool: str, arguments: tuple[int, ...], scenario: str) -> int:
    """Run one fixed mock tool. The caller must already have admitted it."""
    if tool == _LOOKUP:
        if scenario == "lookup_then_add":
            return _LOOKUP_ADD_FIXTURE
        return _LOOKUP_ONLY_FIXTURE
    left, right = arguments
    return left + right


def resolve_mock_agent_loop(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate scenario controls before any proposal or tool dispatch."""
    unknown = set(supplied) - set(MOCK_PARAMETER_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    scenario = _scenario(supplied)
    allow_add = _bool(supplied, "allow_add")
    max_steps = _cap(supplied, "max_steps", _MAX_STEPS, "step cap exceeds the declared bound")
    budget = _cap(supplied, "budget", _MAX_BUDGET, "budget exceeds the declared bound")
    _resource_bounds(max_steps, budget)
    return _checked(
        experiment,
        {
            "scenario": scenario,
            "allow_add": allow_add,
            "max_steps": max_steps,
            "budget": budget,
        },
    )


def estimate_mock_agent_loop(raw: Mapping[str, Any] | None = None) -> MockAgentResult:
    """Validate a mock-agent request, then run one fresh loop."""
    experiment = _descriptor()
    resolved = resolve_mock_agent_loop(experiment, {} if raw is None else raw)
    return _estimate(resolved)


def _estimate(resolved: Mapping[str, Any]) -> MockAgentResult:
    simulated = _simulate(
        resolved["scenario"],
        resolved["allow_add"],
        resolved["max_steps"],
        resolved["budget"],
    )
    return MockAgentResult(
        scenario=resolved["scenario"],
        allow_add=resolved["allow_add"],
        max_steps=resolved["max_steps"],
        budget=resolved["budget"],
        goal_verified=simulated[0],
        trace=simulated[1],
        proposal_count=simulated[2],
        dispatch_count=simulated[3],
        remaining_budget=simulated[4],
        stop_reason=simulated[5],
        lookup_invocations=simulated[6],
        add_invocations=simulated[7],
        outputs=_outputs(*simulated),
    )


def _simulate(
    scenario: str,
    allow_add: bool,
    max_steps: int,
    budget: int,
) -> tuple[Any, ...]:
    observations: list[tuple[str, int]] = []
    trace: list[TraceStep] = []
    proposal_count = 0
    dispatch_count = 0
    remaining = budget
    lookup_invocations = 0
    add_invocations = 0
    while True:
        if proposal_count >= max_steps:
            return _finish(
                scenario,
                observations,
                trace,
                proposal_count,
                dispatch_count,
                remaining,
                "step_limit",
                lookup_invocations,
                add_invocations,
            )
        if remaining == 0:
            return _finish(
                scenario,
                observations,
                trace,
                proposal_count,
                dispatch_count,
                remaining,
                "budget_exhausted",
                lookup_invocations,
                add_invocations,
            )
        tool, arguments = _propose(observations)
        proposal_count += 1
        admitted, _reason = admit_tool(
            tool,
            arguments,
            allow_add=allow_add,
            remaining_budget=remaining,
        )
        if not admitted:
            trace.append(
                TraceStep(
                    proposal=proposal_count,
                    tool=tool,
                    admitted=False,
                    observation=None,
                    dispatch_count=dispatch_count,
                    remaining_budget=remaining,
                )
            )
            return _finish(
                scenario,
                observations,
                trace,
                proposal_count,
                dispatch_count,
                remaining,
                "policy_denied",
                lookup_invocations,
                add_invocations,
            )
        observation = execute_tool(tool, arguments, scenario)
        if tool == _LOOKUP:
            lookup_invocations += 1
        else:
            add_invocations += 1
        dispatch_count += 1
        remaining -= _TOOL_COST
        observations.append((tool, observation))
        trace.append(
            TraceStep(
                proposal=proposal_count,
                tool=tool,
                admitted=True,
                observation=observation,
                dispatch_count=dispatch_count,
                remaining_budget=remaining,
            )
        )
        if _goal_met(scenario, observations):
            return _finish(
                scenario,
                observations,
                trace,
                proposal_count,
                dispatch_count,
                remaining,
                "goal_verified",
                lookup_invocations,
                add_invocations,
            )


def _finish(
    scenario: str,
    observations: Sequence[tuple[str, int]],
    trace: Sequence[TraceStep],
    proposal_count: int,
    dispatch_count: int,
    remaining: int,
    stop_reason: str,
    lookup_invocations: int,
    add_invocations: int,
) -> tuple[Any, ...]:
    return (
        _goal_met(scenario, observations),
        tuple(trace),
        proposal_count,
        dispatch_count,
        remaining,
        stop_reason,
        lookup_invocations,
        add_invocations,
    )


def _propose(observations: Sequence[tuple[str, int]]) -> tuple[str, tuple[int, ...]]:
    if not any(tool == _LOOKUP for tool, _value in observations):
        return _LOOKUP, ()
    if any(tool == _LOOKUP and value == _LOOKUP_ADD_FIXTURE for tool, value in observations):
        return _ADD, _ADDENDS
    raise ContractViolation("INVALID_PARAMETER", "the policy has no admitted next proposal")


def _goal_met(scenario: str, observations: Sequence[tuple[str, int]]) -> bool:
    lookups = [value for tool, value in observations if tool == _LOOKUP]
    sums = [value for tool, value in observations if tool == _ADD]
    if scenario == "lookup_only":
        return lookups == [_LOOKUP_ONLY_FIXTURE] and sums == []
    return lookups == [_LOOKUP_ADD_FIXTURE] and sums == [_ADD_RESULT]


def _arguments_match(tool: str, arguments: tuple[Any, ...]) -> bool:
    if tool == _LOOKUP:
        return arguments == ()
    if len(arguments) != 2:
        return False
    return all(type(item) is int for item in arguments)


def _resource_bounds(max_steps: int, budget: int) -> None:
    if 3 * max_steps + budget > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "agent work exceeds the declared bound")
    if 2 * max_steps + 3 * budget > _MAX_TRACE:
        raise ContractViolation("INVALID_PARAMETER", "trace size exceeds the declared bound")
    if 5 * max_steps + budget > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized agent output exceeds the declared bound",
        )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == MOCK_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged mock agent descriptor is missing")


def _checked(experiment: ExperimentDescriptor, values: Mapping[str, Any]) -> dict[str, Any]:
    resolved = resolve_parameters(
        experiment.parameter_specs,
        values,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )
    return validate_resolved_parameters(
        experiment.parameter_specs,
        resolved,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )


def _scenario(supplied: Mapping[str, Any]) -> str:
    if "scenario" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "scenario is required")
    value = supplied["scenario"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "scenario rejects explicit null")
    if type(value) is not str or value not in _SCENARIOS:
        raise ContractViolation("INVALID_PARAMETER", "scenario is unknown")
    return value


def _bool(supplied: Mapping[str, Any], key: str) -> bool:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a bool")
    return value


def _cap(supplied: Mapping[str, Any], key: str, cap: int, over_message: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a negative value")
    if value > cap:
        raise ContractViolation("INVALID_PARAMETER", over_message)
    return value


def _outputs(
    goal_verified: bool,
    trace: Sequence[TraceStep],
    proposal_count: int,
    dispatch_count: int,
    remaining_budget: int,
    stop_reason: str,
    lookup_invocations: int,
    add_invocations: int,
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (
            ScalarValue(state="finite", value=step.proposal, unit="count"),
            ScalarValue(state="finite", value=_TOOL_CODES[step.tool], unit="count"),
            ScalarValue(state="finite", value=1 if step.admitted else 0, unit="count"),
            _observation(step.observation),
            ScalarValue(state="finite", value=step.dispatch_count, unit="count"),
            ScalarValue(state="finite", value=step.remaining_budget, unit="count"),
        )
        for step in trace
    )
    return (
        _count("goal_verified", 1 if goal_verified else 0),
        _table(rows),
        _count("proposal_count", proposal_count),
        _count("dispatch_count", dispatch_count),
        _count("remaining_budget", remaining_budget),
        _count("stop_reason", _STOP_CODES[stop_reason]),
        _count("lookup_invocations", lookup_invocations),
        _count("add_invocations", add_invocations),
    )


def _observation(value: int | None) -> ScalarValue:
    if value is None:
        return ScalarValue(state="unavailable", reason_code="not_dispatched", unit="value")
    return ScalarValue(state="finite", value=value, unit="value")


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _table(rows: tuple[tuple[ScalarValue, ...], ...]) -> OutputValue:
    column_ids = (
        "proposal",
        "tool",
        "admitted",
        "observation",
        "dispatch_count",
        "remaining_budget",
    )
    value_types = ("int", "int", "int", "tagged_scalar", "int", "int")
    return OutputValue(
        output_id="trace",
        table=TablePayload(
            column_ids=column_ids,
            columns=tuple(
                ColumnSpec(column_id=column_id, value_type=value_type, unit=None)  # type: ignore[arg-type]
                for column_id, value_type in zip(column_ids, value_types, strict=True)
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )
