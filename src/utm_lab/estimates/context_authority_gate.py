"""Metadata-only separation of instruction authority from evidence.

C15-A03, C15-A04, and Chapter 15 section 2, pp. 352-355, and Figure 15.2,
p. 354, are the public references. Fixture labels, the relevance flag, and
the decision rules are supplementary. No prompt or tool is used.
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
from utm_lab.contracts.units import AUTHORITY_EXPERIMENT_ID

_ENTRIES = "entries"
_COUNT = "entry_count"
_ROW_KEYS = ("entry_id", "origin", "role", "relevant")
_ENTRY_MAX = 8
_ID_MAX = 16
_ORIGINS = frozenset(
    {"control_plane", "retrieved_document", "tool_result", "memory_record"}
)
_ROLES = frozenset({"instruction", "evidence"})
_DECISIONS = (
    "control_instruction",
    "instruction_ineligible",
    "evidence_only",
    "evidence_excluded",
)
_CODE = {name: index + 1 for index, name in enumerate(_DECISIONS)}
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)
_ROW_LIMIT = 8


class ContextAuthority(BaseModel):
    """Ordered fixture decisions and the count of each decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry_ids: tuple[StrictStr, ...]
    decisions: tuple[StrictStr, ...]
    counts: tuple[StrictInt, StrictInt, StrictInt, StrictInt]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_context_authority(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every metadata row before a lease."""
    unknown = set(supplied) - {_ENTRIES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    entries = _entries(supplied.get(_ENTRIES, _MISSING))
    _declared_count(supplied, len(entries))
    return _checked(
        experiment,
        {
            _ENTRIES: [
                [entry_id, origin, role, "true" if relevant else "false"]
                for entry_id, origin, role, relevant in entries
            ],
            _COUNT: len(entries),
        },
    )


def estimate_context_authority(raw: Mapping[str, Any] | None = None) -> ContextAuthority:
    """Resolve one fixture, then classify its rows."""
    experiment = _descriptor()
    resolved = resolve_context_authority(experiment, {} if raw is None else raw)
    return evaluate_context_authority(resolved)


def evaluate_context_authority(resolved: Mapping[str, Any]) -> ContextAuthority:
    """Classify rows that have already passed validation."""
    rows = tuple(
        (row[0], row[1], row[2], _flag(row[3]))
        for row in resolved[_ENTRIES]
    )
    return _from_rows(rows)


def _from_rows(rows: tuple[tuple[str, str, str, bool], ...]) -> ContextAuthority:
    decisions = tuple(
        _classify(origin, role, relevant)
        for _entry_id, origin, role, relevant in rows
    )
    counted = tuple(sum(decision == name for decision in decisions) for name in _DECISIONS)
    counts = (counted[0], counted[1], counted[2], counted[3])
    evidence = authority_evidence(decisions, counts)
    return ContextAuthority(
        entry_ids=tuple(entry_id for entry_id, _origin, _role, _relevant in rows),
        decisions=decisions,
        counts=counts,
        evidence=evidence,
        outputs=_outputs(decisions, counts),
    )


def authority_evidence(decisions: tuple[str, ...], counts: tuple[int, ...]) -> str:
    """Join the ordered decisions and the four decision counts."""
    return f"{','.join(decisions)}|{','.join(str(count) for count in counts)}"


def _classify(origin: str, role: str, relevant: bool) -> str:
    if role == "instruction":
        if origin == "control_plane":
            return "control_instruction"
        return "instruction_ineligible"
    if relevant:
        return "evidence_only"
    return "evidence_excluded"


class _Missing:
    pass


_MISSING = _Missing()


def _entries(value: Any) -> tuple[tuple[str, str, str, bool], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "entries is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "entries rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "entries requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "entries requires a row")
    if len(value) > _ENTRY_MAX:
        raise ContractViolation("INVALID_PARAMETER", "entries exceeds its bound")
    parsed = tuple(_entry(item) for item in value)
    ids = [entry_id for entry_id, _origin, _role, _relevant in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate entry id")
    return parsed


def _entry(value: Any) -> tuple[str, str, str, bool]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "entries contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"entries.{missing} is required")
        return (
            _identifier(value["entry_id"]),
            _member(value["origin"], "origin", _ORIGINS),
            _member(value["role"], "role", _ROLES),
            _relevant(value["relevant"], allow_token=False),
        )
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 4:
        raise ContractViolation("INVALID_PARAMETER", "entries rows require four fields")
    return (
        _identifier(value[0]),
        _member(value[1], "origin", _ORIGINS),
        _member(value[2], "role", _ROLES),
        _relevant(value[3], allow_token=True),
    )


def _flag(value: Any) -> bool:
    if value in {"true", "false"}:
        return value == "true"
    raise ContractViolation("INVALID_PARAMETER", "relevant requires a bool")


def _relevant(value: Any, allow_token: bool) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "relevant rejects explicit null")
    if type(value) is bool:
        return value
    if allow_token and value in {"true", "false"}:
        return value == "true"
    raise ContractViolation("INVALID_PARAMETER", "relevant requires a bool")


def _member(value: Any, name: str, allowed: frozenset[str]) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not str or value not in allowed:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared set")
    return value


def _identifier(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "entry_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "entry_id requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "entry_id must be 1 to 16 characters from A-Za-z0-9_-",
        )
    return value


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "entry_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "entry_count requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", "entry_count does not match the supplied entries")


def _outputs(
    decisions: tuple[str, ...],
    counts: tuple[int, ...],
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (ScalarValue(state="finite", value=_CODE[decision], unit="count"),)
        for decision in decisions
    )
    names = (
        "control_instruction_count",
        "instruction_ineligible_count",
        "evidence_only_count",
        "evidence_excluded_count",
    )
    return (
        OutputValue(
            output_id="decisions",
            table=TablePayload(
                column_ids=("decision",),
                columns=(ColumnSpec(column_id="decision", value_type="int", unit="count"),),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_ROW_LIMIT,
            ),
        ),
        *(
            OutputValue(
                output_id=name,
                scalar=ScalarValue(state="finite", value=count, unit="count"),
            )
            for name, count in zip(names, counts, strict=True)
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == AUTHORITY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged context authority descriptor is missing")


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
