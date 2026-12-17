"""Estimate team latency from overlapping processing and serialized communication.

C18-M06, p. 428, and the solved exercise, p. 437, are the public references.
The typed fields, bounds, and handling of ties are supplementary. The result
is an accounting estimate, not a schedule.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import PROXY_EXPERIMENT_ID

_AGENTS = "agents"
_EDGES = "communications"
_AGENT_COUNT = "agent_count"
_EDGE_COUNT = "communication_count"
_AGENT_KEYS = ("agent_id", "processing_ms")
_EDGE_KEYS = ("sender_id", "receiver_id", "communication_ms")
_AGENT_MAX = 8
_EDGE_MAX = 16
_ID_MAX = 16
_DURATION_MAX = 1_000_000
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)
_Agent = tuple[str, int]
_Edge = tuple[str, str, int]


class TeamLatency(BaseModel):
    """Maximum processing, serialized communication, and their exact sum."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_ids: tuple[StrictStr, ...]
    processing: tuple[StrictInt, ...]
    edges: tuple[_Edge, ...]
    tied_ids: tuple[StrictStr, ...]
    max_processing_ms: StrictInt
    communication_sum_ms: StrictInt
    team_latency_ms: StrictInt
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_team_latency(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every agent and communication row before a lease."""
    unknown = set(supplied) - {_AGENTS, _EDGES, _AGENT_COUNT, _EDGE_COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    agents = _agent_rows(supplied.get(_AGENTS, _MISSING))
    edges = _edge_rows(supplied.get(_EDGES, _MISSING))
    _pairs(agents, edges)
    _declared_count(supplied, _AGENT_COUNT, len(agents))
    _declared_count(supplied, _EDGE_COUNT, len(edges))
    return _checked(
        experiment,
        {
            _AGENTS: [_agent_text(row) for row in agents],
            _EDGES: [_edge_text(row) for row in edges],
            _AGENT_COUNT: len(agents),
            _EDGE_COUNT: len(edges),
        },
    )


def estimate_team_latency(raw: Mapping[str, Any] | None = None) -> TeamLatency:
    """Resolve one accounting fixture, then add its proxy terms."""
    experiment = _descriptor()
    resolved = resolve_team_latency(experiment, {} if raw is None else raw)
    return evaluate_team_latency(resolved)


def evaluate_team_latency(resolved: Mapping[str, Any]) -> TeamLatency:
    """Score a fixture that has already passed validation."""
    agents = tuple(_resolved_agent(row) for row in resolved[_AGENTS])
    edges = tuple(_resolved_edge(row) for row in resolved[_EDGES])
    processing = tuple(duration for _agent, duration in agents)
    maximum = max(processing)
    tied = tuple(agent for agent, duration in agents if duration == maximum)
    communication = sum(duration for _sender, _receiver, duration in edges)
    proxy = maximum + communication
    evidence = team_evidence(agents, edges, tied, maximum, communication, proxy)
    return TeamLatency(
        agent_ids=tuple(agent for agent, _duration in agents),
        processing=processing,
        edges=edges,
        tied_ids=tied,
        max_processing_ms=maximum,
        communication_sum_ms=communication,
        team_latency_ms=proxy,
        evidence=evidence,
        outputs=_outputs(processing, edges, maximum, communication, proxy),
    )


def team_evidence(
    agents: tuple[_Agent, ...],
    edges: tuple[_Edge, ...],
    tied: tuple[str, ...],
    maximum: int,
    communication: int,
    proxy: int,
) -> str:
    """Join the declaration-order rows with the proxy terms."""
    agent_body = ";".join(f"{agent}:{duration}" for agent, duration in agents)
    edge_body = ";".join(f"{sender},{receiver}:{duration}" for sender, receiver, duration in edges)
    return (
        f"{len(agents)}|{len(edges)}|{maximum}|{','.join(tied)}|{communication}|{proxy}|"
        f"{agent_body}|{edge_body}"
    )


class _Missing:
    pass


_MISSING = _Missing()


def _agent_rows(value: Any) -> tuple[_Agent, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "agents is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "agents rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "agents requires a list")
    if not 1 <= len(value) <= _AGENT_MAX:
        raise ContractViolation("INVALID_PARAMETER", "agents requires one to eight rows")
    return tuple(_agent(item) for item in value)


def _edge_rows(value: Any) -> tuple[_Edge, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "communications is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "communications rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "communications requires a list")
    if len(value) > _EDGE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "communications exceeds its bound")
    return tuple(_edge(item) for item in value)


def _pairs(agents: tuple[_Agent, ...], edges: tuple[_Edge, ...]) -> None:
    ids = [agent for agent, _duration in agents]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate agent id")
    declared = set(ids)
    seen: set[tuple[str, str]] = set()
    for sender, receiver, _duration in edges:
        if sender == receiver:
            raise ContractViolation("INVALID_PARAMETER", "self pair")
        if sender not in declared or receiver not in declared:
            raise ContractViolation("INVALID_PARAMETER", "unknown agent id")
        key = (sender, receiver)
        if key in seen:
            raise ContractViolation("INVALID_PARAMETER", "duplicate directed pair")
        seen.add(key)


def _agent(value: Any) -> _Agent:
    if isinstance(value, Mapping):
        return _agent_fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise ContractViolation("INVALID_PARAMETER", "agents rows require two fields")
    return _agent_fields({"agent_id": value[0], "processing_ms": value[1]}, allow_token=True)


def _edge(value: Any) -> _Edge:
    if isinstance(value, Mapping):
        return _edge_fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "communications rows require three fields")
    return _edge_fields(
        {"sender_id": value[0], "receiver_id": value[1], "communication_ms": value[2]},
        allow_token=True,
    )


def _agent_fields(value: Mapping[str, Any], allow_token: bool) -> _Agent:
    unknown = set(value) - set(_AGENT_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "agents contains an unknown key")
    if any(key not in value for key in _AGENT_KEYS):
        missing = next(key for key in _AGENT_KEYS if key not in value)
        raise ContractViolation("INVALID_PARAMETER", f"agents.{missing} is required")
    return (
        _identifier(value["agent_id"], "agent_id"),
        _duration(value["processing_ms"], "processing_ms", allow_token),
    )


def _edge_fields(value: Mapping[str, Any], allow_token: bool) -> _Edge:
    unknown = set(value) - set(_EDGE_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "communications contains an unknown key")
    if any(key not in value for key in _EDGE_KEYS):
        missing = next(key for key in _EDGE_KEYS if key not in value)
        raise ContractViolation("INVALID_PARAMETER", f"communications.{missing} is required")
    return (
        _identifier(value["sender_id"], "sender_id"),
        _identifier(value["receiver_id"], "receiver_id"),
        _duration(value["communication_ms"], "communication_ms", allow_token),
    )


def _agent_text(row: _Agent) -> list[str]:
    agent, duration = row
    return [agent, str(duration)]


def _edge_text(row: _Edge) -> list[str]:
    sender, receiver, duration = row
    return [sender, receiver, str(duration)]


def _resolved_agent(row: Sequence[Any]) -> _Agent:
    return _agent_fields({"agent_id": row[0], "processing_ms": row[1]}, allow_token=True)


def _resolved_edge(row: Sequence[Any]) -> _Edge:
    return _edge_fields(
        {"sender_id": row[0], "receiver_id": row[1], "communication_ms": row[2]},
        allow_token=True,
    )


def _duration(value: Any, name: str, allow_token: bool) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is int:
        number = value
    elif allow_token and _canonical(value) is not None:
        number = int(value)
    else:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if number < 0 or number > _DURATION_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return number


def _canonical(value: Any) -> int | None:
    if type(value) is not str or value == "" or not value.isdigit() or str(int(value)) != value:
        return None
    return int(value)


def _identifier(value: Any, name: str) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{name} must be 1 to 16 characters from A-Za-z0-9_-",
        )
    return value


def _declared_count(supplied: Mapping[str, Any], key: str, count: int) -> None:
    if key not in supplied:
        return
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", f"{key} does not match the supplied rows")


def _count(output_id: str, value: int, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _table(output_id: str, rows: tuple[tuple[ScalarValue, ...], ...], limit: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="int", unit="ms"),),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=limit,
        ),
    )


def _outputs(
    processing: tuple[int, ...],
    edges: tuple[_Edge, ...],
    maximum: int,
    communication: int,
    proxy: int,
) -> tuple[OutputValue, ...]:
    flags = tuple(
        (
            ScalarValue(state="finite", value=duration, unit="ms"),
            ScalarValue(
                state="finite",
                value=1 if duration == maximum else 0,
                unit="count",
            ),
        )
        for duration in processing
    )
    communications = tuple(
        (ScalarValue(state="finite", value=duration, unit="ms"),)
        for _sender, _receiver, duration in edges
    )
    return (
        _count("agent_count", len(processing), "count"),
        _count("communication_count", len(edges), "count"),
        _count("max_processing_ms", maximum, "ms"),
        _count("communication_sum_ms", communication, "ms"),
        _count("team_latency_ms", proxy, "ms"),
        OutputValue(
            output_id="agents",
            table=TablePayload(
                column_ids=("processing_ms", "tied"),
                columns=(
                    ColumnSpec(column_id="processing_ms", value_type="int", unit="ms"),
                    ColumnSpec(column_id="tied", value_type="int", unit="count"),
                ),
                rows=flags,
                total_count=len(flags),
                truncated=False,
                row_limit=_AGENT_MAX,
            ),
        ),
        _table(
            "communications",
            communications,
            _EDGE_MAX,
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == PROXY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged team latency descriptor is missing")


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
