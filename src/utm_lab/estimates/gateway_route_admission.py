"""Synthetic gateway admission over one fixed in-memory endpoint registry.

C12-A04 and Chapter 12 section 3, pp. 286-288, and C12-A12 with Code 12.2.py,
p. 296, are the public references. The fixed registry, simulated caller scope,
smaller bounds, and least-load selection are supplementary.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import GATEWAY_EXPERIMENT_ID

_ROUTED = "routed"
_DENIED = "policy_denied"
_NONE = "no_eligible_endpoint"
_DECISION_CODES = {_ROUTED: 1, _DENIED: 2, _NONE: 3}
_IDENTIFIER_ALPHABET = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)
_MAX_IDENTIFIER = 16
_MAX_TEXT = 32
_RAW_KEYS = (
    "caller_scope",
    "correlation_id",
    "tenant_id",
    "route_name",
    "model_version",
    "input_text",
    "context_blob",
)
_RESOLVED_KEYS = (*_RAW_KEYS, "input_length")


class EndpointRecord(BaseModel):
    """One fixed registry row. The registry is not mutated."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    endpoint_id: StrictStr
    tenant_id: StrictStr
    route_name: StrictStr
    model_version: StrictStr
    healthy: StrictBool
    load: StrictInt


class GatewayRouteResult(BaseModel):
    """Caller-scope decision, eligible count, and a selected id only when routed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    caller_scope: StrictStr
    correlation_id: StrictStr
    tenant_id: StrictStr
    route_name: StrictStr
    model_version: StrictStr
    input_text: StrictStr
    context_blob: StrictStr | None = None
    input_length: StrictInt
    decision: StrictStr
    eligible_count: StrictInt
    selected_id: StrictStr | None = None
    outputs: tuple[OutputValue, ...]


def _endpoint(
    endpoint_id: str,
    tenant_id: str,
    model_version: str,
    healthy: bool,
    load: int,
) -> EndpointRecord:
    return EndpointRecord(
        endpoint_id=endpoint_id,
        tenant_id=tenant_id,
        route_name="summarize",
        model_version=model_version,
        healthy=healthy,
        load=load,
    )


_ENDPOINTS = (
    _endpoint("a-fast", "tenant-a", "v1", False, 0),
    _endpoint("a-blue", "tenant-a", "v1", True, 2),
    _endpoint("a-green", "tenant-a", "v1", True, 2),
    _endpoint("a-v2", "tenant-a", "v2", True, 0),
    _endpoint("b-low", "tenant-b", "v1", True, 0),
)
_ENDPOINT_CODES = {"a-blue": 1, "a-green": 2, "a-v2": 3, "b-low": 4}


def resolve_gateway_route(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the whole envelope before a lease or a registry lookup."""
    _reject_unknown(supplied)
    caller = _identifier(supplied, "caller_scope")
    correlation = _identifier(supplied, "correlation_id")
    tenant = _identifier(supplied, "tenant_id")
    route = _identifier(supplied, "route_name")
    version = _identifier(supplied, "model_version")
    text = _text(supplied, "input_text")
    context = _context(supplied)
    length = len(text)
    if "input_length" in supplied:
        declared = _length(supplied["input_length"])
        if declared != length:
            raise ContractViolation("INVALID_PARAMETER", "input_length does not match input_text")
    values: dict[str, Any] = {
        "caller_scope": caller,
        "correlation_id": correlation,
        "tenant_id": tenant,
        "route_name": route,
        "model_version": version,
        "input_text": text,
        "input_length": length,
    }
    if context is not None:
        values["context_blob"] = context
    return _checked(experiment, values)


def estimate_gateway_route(raw: Mapping[str, Any] | None = None) -> GatewayRouteResult:
    """Resolve one envelope, then apply scope and least-load admission."""
    experiment = _descriptor()
    resolved = resolve_gateway_route(experiment, {} if raw is None else raw)
    decision, eligible_count, selected = evaluate_gateway_route(
        resolved["caller_scope"],
        resolved["tenant_id"],
        resolved["route_name"],
        resolved["model_version"],
    )
    estimate = GatewayRouteResult(
        caller_scope=resolved["caller_scope"],
        correlation_id=resolved["correlation_id"],
        tenant_id=resolved["tenant_id"],
        route_name=resolved["route_name"],
        model_version=resolved["model_version"],
        input_text=resolved["input_text"],
        context_blob=resolved.get("context_blob"),
        input_length=resolved["input_length"],
        decision=decision,
        eligible_count=eligible_count,
        selected_id=selected,
        outputs=(),
    )
    return estimate.model_copy(update={"outputs": _outputs(estimate)})


def evaluate_gateway_route(
    caller_scope: str,
    tenant_id: str,
    route_name: str,
    model_version: str,
) -> tuple[str, int, str | None]:
    """Deny a tenant mismatch. Otherwise select the least-loaded healthy endpoint."""
    if caller_scope != tenant_id:
        return _DENIED, 0, None
    eligible, selected = admit_route(tenant_id, route_name, model_version)
    if selected is None:
        return _NONE, 0, None
    return _ROUTED, len(eligible), selected.endpoint_id


def admit_route(
    tenant_id: str,
    route_name: str,
    model_version: str,
) -> tuple[tuple[EndpointRecord, ...], EndpointRecord | None]:
    """Filter the fixed registry. Declaration order breaks equal loads."""
    eligible = tuple(
        endpoint
        for endpoint in _ENDPOINTS
        if endpoint.tenant_id == tenant_id
        and endpoint.route_name == route_name
        and endpoint.model_version == model_version
        and endpoint.healthy
    )
    if not eligible:
        return (), None
    least_load = min(endpoint.load for endpoint in eligible)
    selected = next(endpoint for endpoint in eligible if endpoint.load == least_load)
    return eligible, selected


def _reject_unknown(supplied: Mapping[str, Any]) -> None:
    allowed = set(_RESOLVED_KEYS) if "input_length" in supplied else set(_RAW_KEYS)
    if set(supplied) - allowed:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")


def _identifier(supplied: Mapping[str, Any], key: str) -> str:
    value = _required_string(supplied, key)
    trimmed = value.strip()
    if trimmed == "":
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be nonempty")
    if len(trimmed) > _MAX_IDENTIFIER:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds the declared bound")
    if any(character not in _IDENTIFIER_ALPHABET for character in trimmed):
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{key} contains a character outside the ASCII identifier alphabet",
        )
    return trimmed


def _text(supplied: Mapping[str, Any], key: str) -> str:
    value = _required_string(supplied, key)
    trimmed = value.strip()
    if trimmed == "":
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be nonempty")
    if len(trimmed) > _MAX_TEXT:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds the declared bound")
    if any(not _printable(character) for character in trimmed):
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{key} contains a character outside the declared text",
        )
    return trimmed


def _context(supplied: Mapping[str, Any]) -> str | None:
    if "context_blob" not in supplied or supplied["context_blob"] is None:
        return None
    value = supplied["context_blob"]
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "context_blob requires a string")
    trimmed = value.strip()
    if trimmed == "":
        raise ContractViolation("INVALID_PARAMETER", "context_blob must be nonempty")
    if len(trimmed) > _MAX_TEXT:
        raise ContractViolation("INVALID_PARAMETER", "context_blob exceeds the declared bound")
    if any(not _printable(character) for character in trimmed):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "context_blob contains a character outside the declared text",
        )
    return trimmed


def _required_string(supplied: Mapping[str, Any], key: str) -> str:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a string")
    return value


def _length(value: Any) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "input_length rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "input_length requires an int")
    if value < 1 or value > _MAX_TEXT:
        raise ContractViolation("INVALID_PARAMETER", "input_length is outside the declared range")
    return value


def _printable(character: str) -> bool:
    return " " <= character <= "~"


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == GATEWAY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged gateway route descriptor is missing")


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


def _outputs(estimate: GatewayRouteResult) -> tuple[OutputValue, ...]:
    outputs = [
        _count("decision", _DECISION_CODES[estimate.decision]),
        _count("eligible_count", estimate.eligible_count),
    ]
    if estimate.selected_id is not None:
        outputs.append(_count("selected_endpoint", _ENDPOINT_CODES[estimate.selected_id]))
    return tuple(outputs)


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
