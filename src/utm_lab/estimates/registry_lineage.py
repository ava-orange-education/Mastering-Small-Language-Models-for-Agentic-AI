"""Deterministic lineage for a bounded synthetic artifact graph.

C13-A03, C13-A04, and Chapter 13 section 2, pp. 306-309, are the public
references. Code 13.1.yaml is pp. 307-308. Multiple parents, deterministic
topological ordering, and the synthetic fixture are supplementary.
"""

from collections.abc import Mapping
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import LINEAGE_EXPERIMENT_ID

_MAX_ARTIFACTS = 8
_MAX_PARENTS = 4
_MAX_EDGES = 8
_MAX_ID_LENGTH = 16
_MAX_EVIDENCE = 160
_IDENTIFIER = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-")
_ROWS = "artifacts"
_TARGET = "target_id"
_COUNT = "artifact_count"


class _Graph(NamedTuple):
    rows: tuple[tuple[str, tuple[str, ...]], ...]
    target_id: str
    edge_count: int


class _Lineage(NamedTuple):
    order: tuple[str, ...]
    direct_parents: tuple[str, ...]
    ancestors: tuple[str, ...]
    artifact_count: int
    edge_count: int
    ancestor_count: int


class RegistryLineage(BaseModel):
    """Full order, direct parents, ancestors, and the three exact counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_id: StrictStr
    artifact_count: StrictInt
    edge_count: StrictInt
    ancestor_count: StrictInt
    order: tuple[StrictStr, ...]
    direct_parents: tuple[StrictStr, ...]
    ancestors: tuple[StrictStr, ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_registry_lineage(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the whole artifact graph before a lease."""
    unknown = set(supplied) - {_ROWS, _TARGET, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    graph = _graph(supplied)
    _count(supplied, graph)
    lineage = _lineage(graph)
    if len(lineage_evidence(lineage)) > _MAX_EVIDENCE:
        raise ContractViolation("INVALID_PARAMETER", "lineage exceeds its output bound")
    return _checked(
        experiment,
        {
            _ROWS: _encoded_rows(graph),
            _TARGET: graph.target_id,
            _COUNT: len(graph.rows),
        },
    )


def estimate_registry_lineage(raw: Mapping[str, Any] | None = None) -> RegistryLineage:
    """Resolve one synthetic registry graph, then report its lineage."""
    experiment = _descriptor()
    resolved = resolve_registry_lineage(experiment, {} if raw is None else raw)
    lineage = evaluate_registry_lineage(resolved)
    return RegistryLineage(
        target_id=resolved[_TARGET],
        artifact_count=lineage.artifact_count,
        edge_count=lineage.edge_count,
        ancestor_count=lineage.ancestor_count,
        order=lineage.order,
        direct_parents=lineage.direct_parents,
        ancestors=lineage.ancestors,
        evidence=lineage_evidence(lineage),
        outputs=_outputs(lineage),
    )


def evaluate_registry_lineage(resolved: Mapping[str, Any]) -> _Lineage:
    """Order a graph that has already passed validation."""
    return _lineage(_graph(resolved))


def _encoded_rows(graph: _Graph) -> list[list[str]]:
    return [[artifact_id, *parents] for artifact_id, parents in graph.rows]


def lineage_evidence(lineage: _Lineage) -> str:
    """Join the full order, direct parents, and ancestors without spaces."""
    return "|".join(
        (
            ",".join(lineage.order),
            ",".join(lineage.direct_parents),
            ",".join(lineage.ancestors),
        )
    )


def _graph(supplied: Mapping[str, Any]) -> _Graph:
    if _ROWS not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "artifacts is required")
    rows = _rows(supplied[_ROWS])
    if _TARGET not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "target_id is required")
    target_id = _identifier(supplied[_TARGET], "target_id")
    known = {artifact_id for artifact_id, _parents in rows}
    if target_id not in known:
        raise ContractViolation("INVALID_PARAMETER", "target id is missing")
    edges = 0
    for _artifact_id, parents in rows:
        for parent in parents:
            if parent not in known:
                raise ContractViolation("INVALID_PARAMETER", "parent id is missing")
        edges += len(parents)
    if edges > _MAX_EDGES:
        raise ContractViolation("INVALID_PARAMETER", "lineage exceeds its work bound")
    return _Graph(rows=rows, target_id=target_id, edge_count=edges)


def _rows(value: Any) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "artifacts rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "artifacts requires a matrix")
    if len(value) < 1:
        raise ContractViolation("INVALID_PARAMETER", "artifact collection is required")
    if len(value) > _MAX_ARTIFACTS:
        raise ContractViolation("INVALID_PARAMETER", "artifact collection exceeds its bound")
    rows: list[tuple[str, tuple[str, ...]]] = []
    seen: set[str] = set()
    for row in value:
        parsed = _row(row)
        if parsed[0] in seen:
            raise ContractViolation("INVALID_PARAMETER", "duplicate artifact id")
        seen.add(parsed[0])
        rows.append(parsed)
    return tuple(rows)


def _row(value: Any) -> tuple[str, tuple[str, ...]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "artifacts must contain lists")
    if len(value) < 1:
        raise ContractViolation("INVALID_PARAMETER", "artifact id is required")
    if len(value) > _MAX_PARENTS + 1:
        raise ContractViolation("INVALID_PARAMETER", "parent list exceeds its bound")
    artifact_id = _identifier(value[0], "artifact id")
    parents = tuple(_identifier(item, "parent id") for item in value[1:])
    if len(parents) != len(set(parents)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate parent id")
    if artifact_id in parents:
        raise ContractViolation("INVALID_PARAMETER", "artifact references itself")
    return artifact_id, parents


def _identifier(value: Any, field_name: str) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{field_name} rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", f"{field_name} requires a string")
    if not 1 <= len(value) <= _MAX_ID_LENGTH or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{field_name} must be 1 to 16 characters from A-Za-z0-9._-",
        )
    return value


def _count(supplied: Mapping[str, Any], graph: _Graph) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "artifact_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "artifact_count requires an int")
    if value != len(graph.rows):
        raise ContractViolation("INVALID_PARAMETER", "artifact_count is outside the declared range")


def _lineage(graph: _Graph) -> _Lineage:
    nodes = [artifact_id for artifact_id, _parents in graph.rows]
    parents = {artifact_id: parent_ids for artifact_id, parent_ids in graph.rows}
    index = {node: position for position, node in enumerate(nodes)}
    remaining = {node: len(parents[node]) for node in nodes}
    children: dict[str, list[str]] = {node: [] for node in nodes}
    for node in nodes:
        for parent in parents[node]:
            children[parent].append(node)
    eligible = [node for node in nodes if remaining[node] == 0]
    order: list[str] = []
    while eligible:
        eligible.sort(key=index.__getitem__)
        node = eligible.pop(0)
        order.append(node)
        for child in children[node]:
            remaining[child] -= 1
            if remaining[child] == 0:
                eligible.append(child)
    if len(order) != len(nodes):
        raise ContractViolation("INVALID_PARAMETER", "lineage contains a cycle")
    seen: set[str] = set()
    stack = list(parents[graph.target_id])
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(parents[node])
    ancestors = tuple(node for node in order if node in seen)
    return _Lineage(
        order=tuple(order),
        direct_parents=parents[graph.target_id],
        ancestors=ancestors,
        artifact_count=len(nodes),
        edge_count=graph.edge_count,
        ancestor_count=len(ancestors),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == LINEAGE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged registry lineage descriptor is missing")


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


def _outputs(lineage: _Lineage) -> tuple[OutputValue, ...]:
    return (
        _count_output("artifact_count", lineage.artifact_count),
        _count_output("edge_count", lineage.edge_count),
        _count_output("ancestor_count", lineage.ancestor_count),
    )


def _count_output(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
