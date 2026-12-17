"""Scoped read of one fixed synthetic memory fixture.

C11-A10 and C11-A11, Chapter 11 section 5, pp. 265-268, and Figure 11.4,
p. 268, are the public references. The fixed fixture, exact scope matching,
and the strict expiry boundary are supplementary.
"""

from collections.abc import Mapping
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
from utm_lab.contracts.units import SCOPED_EXPERIMENT_ID

_MAX_TICK = 16
_MAX_SCOPE = 16
_SCOPES = ("scope_a", "scope_b", "scope_c")
_VERIFIED = "verified"
_TABLE_ROW_LIMIT = 16
_SUPPLIED_KEYS = ("scope", "as_of")


class MemoryRecord(BaseModel):
    """One immutable synthetic memory record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: StrictStr
    scope: StrictStr
    status: StrictStr
    expires_at: StrictInt | None
    content: StrictStr


class ScopedReadResult(BaseModel):
    """Eligible records in fixture declaration order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scope: StrictStr
    as_of: StrictInt
    records: tuple[MemoryRecord, ...]
    returned_count: StrictInt
    outputs: tuple[OutputValue, ...]


def _record(
    record_id: str,
    scope: str,
    status: str,
    expires_at: int | None,
    content: str,
) -> MemoryRecord:
    return MemoryRecord(
        record_id=record_id,
        scope=scope,
        status=status,
        expires_at=expires_at,
        content=content,
    )


FIXTURE: tuple[MemoryRecord, ...] = (
    _record("a_current", "scope_a", _VERIFIED, 10, "sentinel-current-a-91f3"),
    _record("b_current", "scope_b", _VERIFIED, 10, "sentinel-current-b-c4e8"),
    _record("a_provisional", "scope_a", "provisional", None, "sentinel-provisional-a-77ab"),
    _record("a_old", "scope_a", "superseded", None, "sentinel-superseded-a-22d1"),
    _record("a_revoked", "scope_a", "revoked", None, "sentinel-revoked-a-18c0"),
    _record("a_stable", "scope_a", _VERIFIED, None, "sentinel-stable-a-44be"),
    _record("a_expired", "scope_a", _VERIFIED, 4, "sentinel-expired-a-90aa"),
)


def resolve_scoped_memory(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the scope selector and tick before reading the fixture."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    scope = _scope(supplied)
    as_of = _as_of(supplied)
    return _checked(experiment, {"scope": scope, "as_of": as_of})


def estimate_scoped_memory(raw: Mapping[str, Any] | None = None) -> ScopedReadResult:
    """Resolve one request, then return the eligible fixture prefix."""
    experiment = _descriptor()
    resolved = resolve_scoped_memory(experiment, {} if raw is None else raw)
    records = select_records(resolved["scope"], resolved["as_of"])
    return _assemble(resolved, records)


def select_records(scope: str, as_of: int) -> tuple[MemoryRecord, ...]:
    """Keep fixture order. Eligibility uses a strict expiry upper bound."""
    return tuple(record for record in FIXTURE if _eligible(record, scope, as_of))


def _eligible(record: MemoryRecord, scope: str, as_of: int) -> bool:
    if record.scope != scope or record.status != _VERIFIED:
        return False
    if record.expires_at is None:
        return True
    return as_of < record.expires_at


def _assemble(
    resolved: Mapping[str, Any],
    records: tuple[MemoryRecord, ...],
) -> ScopedReadResult:
    if any(not _eligible(record, resolved["scope"], resolved["as_of"]) for record in records):
        raise ContractViolation("OUTPUT_CONTRACT", "scoped read returned an ineligible record")
    return ScopedReadResult(
        scope=resolved["scope"],
        as_of=resolved["as_of"],
        records=records,
        returned_count=len(records),
        outputs=_outputs(records),
    )


def _scope(supplied: Mapping[str, Any]) -> str:
    if "scope" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "scope is required")
    value = supplied["scope"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "scope rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "scope requires a string")
    if len(value) > _MAX_SCOPE:
        raise ContractViolation("INVALID_PARAMETER", "scope exceeds the declared bound")
    if value not in _SCOPES:
        raise ContractViolation("INVALID_PARAMETER", "scope is not an allowed selector")
    return value


def _as_of(supplied: Mapping[str, Any]) -> int:
    if "as_of" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "as_of is required")
    value = supplied["as_of"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "as_of rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "as_of requires an int")
    if value < 0 or value > _MAX_TICK:
        raise ContractViolation("INVALID_PARAMETER", "as_of is outside the declared range")
    return value


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == SCOPED_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged scoped memory descriptor is missing")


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


def _outputs(records: tuple[MemoryRecord, ...]) -> tuple[OutputValue, ...]:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="unavailable", reason_code=record.record_id, unit="id"),
            ScalarValue(state="unavailable", reason_code=record.content, unit="content"),
        )
        for index, record in enumerate(records)
    )
    return (
        _table(
            "records",
            ("position", "record_id", "content"),
            ("int", "tagged_scalar", "tagged_scalar"),
            rows,
        ),
        _count("returned_count", len(records)),
    )


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    value_types: tuple[str, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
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


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
