"""Synthetic host and device sequence capacity from fixed MiB reservations.

C14-M04, p. 338, is the public reference. The fixed host RAM and device VRAM
fixture, integer MiB accounting, and identical per-sequence costs are
supplementary. The two memory budgets are independent.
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
from utm_lab.contracts.units import MEMORY_EXPERIMENT_ID

_HOST = "host"
_DEVICE = "device"
_SPAN = "kv_span_mib"
_FIELDS = (
    "available_mib",
    "weights_mib",
    "activations_mib",
    "runtime_mib",
    "buffers_mib",
    "safety_mib",
    "kv_per_sequence_mib",
)
_MIB_MAX = 1_000_000
_FEASIBLE = "base_feasible"
_INFEASIBLE = "base_infeasible"
_NO_LIMIT = "no_sequence_limit"
_DECISION_CODE = {_FEASIBLE: 1, _INFEASIBLE: 2}


class MemoryDomain(BaseModel):
    """Independent domain accounting and the shared sequence limit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: tuple[StrictInt, StrictInt, StrictInt, StrictInt, StrictInt, StrictInt, StrictInt]
    device: tuple[StrictInt, StrictInt, StrictInt, StrictInt, StrictInt, StrictInt, StrictInt]
    host_fixed_mib: StrictInt
    host_headroom_mib: StrictInt
    device_fixed_mib: StrictInt
    device_headroom_mib: StrictInt
    host_sequence_limit: int | None
    device_sequence_limit: int | None
    sequence_limit: int | None
    decision: StrictStr
    decision_code: StrictInt
    limiting_domains: tuple[StrictStr, ...]
    affected_domains: tuple[StrictStr, ...]
    host_residual_mib: int | None
    device_residual_mib: int | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_memory_domain(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate both domains and the KV-cost rule before a lease."""
    unknown = set(supplied) - {_HOST, _DEVICE, _SPAN}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    host = _domain(supplied, _HOST)
    device = _domain(supplied, _DEVICE)
    if host[6] == 0 and device[6] == 0:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "kv_per_sequence_mib must be positive in at least one domain",
        )
    span = max(host[6], device[6])
    _declared_span(supplied, span)
    return _checked(
        experiment,
        {_HOST: list(host), _DEVICE: list(device), _SPAN: span},
    )


def estimate_memory_domain(raw: Mapping[str, Any] | None = None) -> MemoryDomain:
    """Resolve one synthetic pair of budgets, then account for sequences."""
    experiment = _descriptor()
    resolved = resolve_memory_domain(experiment, {} if raw is None else raw)
    return evaluate_memory_domain(resolved)


def evaluate_memory_domain(resolved: Mapping[str, Any]) -> MemoryDomain:
    """Account for domains that have already passed validation."""
    host = _seven(resolved[_HOST])
    device = _seven(resolved[_DEVICE])
    host_fixed, host_headroom, host_kv = _parts(host)
    device_fixed, device_headroom, device_kv = _parts(device)
    host_limit, host_reason = _local_limit(host_headroom, host_kv)
    device_limit, device_reason = _local_limit(device_headroom, device_kv)
    affected = tuple(
        name
        for name, headroom in ((_HOST, host_headroom), (_DEVICE, device_headroom))
        if headroom < 0
    )
    if affected:
        return _result(
            host,
            device,
            host_fixed,
            host_headroom,
            device_fixed,
            device_headroom,
            host_limit,
            host_reason,
            device_limit,
            device_reason,
            None,
            _INFEASIBLE,
            _INFEASIBLE,
            (),
            affected,
            None,
            None,
        )
    finite = tuple(
        (name, limit)
        for name, limit in ((_HOST, host_limit), (_DEVICE, device_limit))
        if limit is not None
    )
    sequence_limit = min(limit for _name, limit in finite)
    limiting = tuple(name for name, limit in finite if limit == sequence_limit)
    return _result(
        host,
        device,
        host_fixed,
        host_headroom,
        device_fixed,
        device_headroom,
        host_limit,
        host_reason,
        device_limit,
        device_reason,
        sequence_limit,
        None,
        _FEASIBLE,
        limiting,
        (),
        host_headroom - sequence_limit * host_kv,
        device_headroom - sequence_limit * device_kv,
    )


def memory_evidence(
    decision: str,
    sequence_limit: int | None,
    names: tuple[str, ...],
    host_fixed: int,
    host_headroom: int,
    host_limit: int | None,
    host_reason: str | None,
    device_fixed: int,
    device_headroom: int,
    device_limit: int | None,
    device_reason: str | None,
    host_residual: int | None,
    device_residual: int | None,
) -> str:
    """Join the decision, shared limit, and both domain ledgers."""
    shown_limit = _INFEASIBLE if sequence_limit is None else str(sequence_limit)
    return "|".join(
        (
            decision,
            shown_limit,
            ",".join(names),
            _ledger(host_fixed, host_headroom, host_limit, host_reason),
            _ledger(device_fixed, device_headroom, device_limit, device_reason),
            f"{_shown(host_residual, _INFEASIBLE)},{_shown(device_residual, _INFEASIBLE)}",
        )
    )


def _domain(supplied: Mapping[str, Any], name: str) -> tuple[int, ...]:
    if name not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    value = supplied[name]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if isinstance(value, Mapping):
        unknown = set(value) - set(_FIELDS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", f"{name} contains an unknown key")
        missing = [key for key in _FIELDS if key not in value]
        if missing:
            raise ContractViolation("INVALID_PARAMETER", f"{name}.{missing[0]} is required")
        return tuple(_quantity(value[key], f"{name}.{key}") for key in _FIELDS)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 7:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires the seven named quantities")
    return tuple(_quantity(item, name) for item in value)


def _quantity(value: Any, name: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if value < 0 or value > _MIB_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return value


def _declared_span(supplied: Mapping[str, Any], span: int) -> None:
    if _SPAN not in supplied:
        return
    value = supplied[_SPAN]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "kv_span_mib rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "kv_span_mib requires an int")
    if value != span:
        raise ContractViolation("INVALID_PARAMETER", "kv_span_mib does not match the supplied domains")


def _seven(value: Sequence[int]) -> tuple[int, int, int, int, int, int, int]:
    return value[0], value[1], value[2], value[3], value[4], value[5], value[6]


def _parts(values: tuple[int, int, int, int, int, int, int]) -> tuple[int, int, int]:
    fixed = values[1] + values[2] + values[3] + values[4] + values[5]
    return fixed, values[0] - fixed, values[6]


def _local_limit(headroom: int, kv_per_sequence: int) -> tuple[int | None, str | None]:
    if headroom < 0:
        return None, _INFEASIBLE
    if kv_per_sequence == 0:
        return None, _NO_LIMIT
    return headroom // kv_per_sequence, None


def _result(
    host: tuple[int, int, int, int, int, int, int],
    device: tuple[int, int, int, int, int, int, int],
    host_fixed: int,
    host_headroom: int,
    device_fixed: int,
    device_headroom: int,
    host_limit: int | None,
    host_reason: str | None,
    device_limit: int | None,
    device_reason: str | None,
    sequence_limit: int | None,
    sequence_reason: str | None,
    decision: str,
    limiting: tuple[str, ...],
    affected: tuple[str, ...],
    host_residual: int | None,
    device_residual: int | None,
) -> MemoryDomain:
    names = affected if decision == _INFEASIBLE else limiting
    evidence = memory_evidence(
        decision,
        sequence_limit,
        names,
        host_fixed,
        host_headroom,
        host_limit,
        host_reason,
        device_fixed,
        device_headroom,
        device_limit,
        device_reason,
        host_residual,
        device_residual,
    )
    return MemoryDomain(
        host=host,
        device=device,
        host_fixed_mib=host_fixed,
        host_headroom_mib=host_headroom,
        device_fixed_mib=device_fixed,
        device_headroom_mib=device_headroom,
        host_sequence_limit=host_limit,
        device_sequence_limit=device_limit,
        sequence_limit=sequence_limit,
        decision=decision,
        decision_code=_DECISION_CODE[decision],
        limiting_domains=limiting,
        affected_domains=affected,
        host_residual_mib=host_residual,
        device_residual_mib=device_residual,
        evidence=evidence,
        outputs=_outputs(
            decision,
            sequence_limit,
            sequence_reason,
            host_fixed,
            host_headroom,
            device_fixed,
            device_headroom,
            host_limit,
            host_reason,
            device_limit,
            device_reason,
            host_residual,
            device_residual,
            len(limiting),
        ),
    )


def _ledger(fixed: int, headroom: int, limit: int | None, reason: str | None) -> str:
    return f"{fixed},{headroom},{_shown(limit, reason or _NO_LIMIT)}"


def _shown(value: int | None, reason: str) -> str:
    if value is None:
        return reason
    return str(value)


def _outputs(
    decision: str,
    sequence_limit: int | None,
    sequence_reason: str | None,
    host_fixed: int,
    host_headroom: int,
    device_fixed: int,
    device_headroom: int,
    host_limit: int | None,
    host_reason: str | None,
    device_limit: int | None,
    device_reason: str | None,
    host_residual: int | None,
    device_residual: int | None,
    limiter_count: int,
) -> tuple[OutputValue, ...]:
    return (
        _count("decision", _DECISION_CODE[decision], "count"),
        _optional("sequence_limit", sequence_limit, sequence_reason, "count"),
        _count("host_fixed_mib", host_fixed, "MiB"),
        _count("host_headroom_mib", host_headroom, "MiB"),
        _count("device_fixed_mib", device_fixed, "MiB"),
        _count("device_headroom_mib", device_headroom, "MiB"),
        _optional("host_sequence_limit", host_limit, host_reason, "count"),
        _optional("device_sequence_limit", device_limit, device_reason, "count"),
        _optional("host_residual_mib", host_residual, _INFEASIBLE, "MiB"),
        _optional("device_residual_mib", device_residual, _INFEASIBLE, "MiB"),
        _count("limiter_count", limiter_count, "count"),
    )


def _optional(output_id: str, value: int | None, reason: str | None, unit: str) -> OutputValue:
    if value is None:
        cell = ScalarValue(state="unavailable", reason_code=reason or _INFEASIBLE, unit=unit)
    else:
        cell = ScalarValue(state="finite", value=value, unit=unit)
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit=unit),),
            rows=((cell,),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _count(output_id: str, value: int, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == MEMORY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged memory domain descriptor is missing")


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
