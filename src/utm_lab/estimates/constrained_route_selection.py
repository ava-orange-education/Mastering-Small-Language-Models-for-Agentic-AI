"""Select the highest-quality feasible route from one synthetic request.

C18-M02, p. 421, C18-M04, p. 423, and the worked routing example, p. 437,
are the public references. Integer units, availability and locality flags,
bounds, and declaration-order tie resolution are supplementary.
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
from utm_lab.contracts.units import ROUTE_EXPERIMENT_ID

_LATENCY = "max_latency_ms"
_MEMORY = "max_memory_mib"
_POWER = "max_peak_power_mw"
_THERMAL = "max_thermal_load_units"
_LOCAL = "require_local"
_CANDIDATES = "candidates"
_COUNT = "candidate_count"
_ROW_KEYS = (
    "route_id",
    "quality_bps",
    "latency_ms",
    "memory_mib",
    "peak_power_mw",
    "thermal_load_units",
    "available",
    "is_local",
)
_REASONS = (
    "unavailable",
    "locality_required",
    "latency_exceeded",
    "memory_exceeded",
    "peak_power_exceeded",
    "thermal_load_exceeded",
)
_RESOURCE_MAX = 1_000_000
_THERMAL_MAX = 100
_QUALITY_MAX = 10_000
_CANDIDATE_MAX = 8
_ID_MAX = 16
_SELECTED = "selected"
_NONE = "no_feasible_route"
_STATUS_CODE = {_SELECTED: 1, _NONE: 2}
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)
_Row = tuple[str, int, int, int, int, int, bool, bool]


class RouteSelection(BaseModel):
    """Ordered route assessments and one declaration-order selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: StrictStr
    status_code: StrictInt
    feasible_count: StrictInt
    selected_id: StrictStr | None
    selected_quality: StrictInt | None
    route_ids: tuple[StrictStr, ...]
    feasible_flags: tuple[StrictInt, ...]
    reason_rows: tuple[tuple[StrictStr, ...], ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_route_selection(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every limit and route before a lease."""
    unknown = set(supplied) - {_LATENCY, _MEMORY, _POWER, _THERMAL, _LOCAL, _CANDIDATES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    latency = _integer(supplied.get(_LATENCY, _MISSING), _LATENCY, 0, _RESOURCE_MAX, False)
    memory = _integer(supplied.get(_MEMORY, _MISSING), _MEMORY, 0, _RESOURCE_MAX, False)
    power = _integer(supplied.get(_POWER, _MISSING), _POWER, 0, _RESOURCE_MAX, False)
    thermal = _integer(supplied.get(_THERMAL, _MISSING), _THERMAL, 0, _THERMAL_MAX, False)
    require_local = _flag(supplied.get(_LOCAL, _MISSING), _LOCAL, allow_token=False)
    candidates = _candidates(supplied.get(_CANDIDATES, _MISSING))
    _declared_count(supplied, len(candidates))
    return _checked(
        experiment,
        {
            _LATENCY: latency,
            _MEMORY: memory,
            _POWER: power,
            _THERMAL: thermal,
            _LOCAL: require_local,
            _CANDIDATES: [_row_text(row) for row in candidates],
            _COUNT: len(candidates),
        },
    )


def estimate_route_selection(raw: Mapping[str, Any] | None = None) -> RouteSelection:
    """Resolve one request, then select its feasible route."""
    experiment = _descriptor()
    resolved = resolve_route_selection(experiment, {} if raw is None else raw)
    return evaluate_route_selection(resolved)


def evaluate_route_selection(resolved: Mapping[str, Any]) -> RouteSelection:
    """Select from a fixture that has already passed validation."""
    limits = (
        int(resolved[_LATENCY]),
        int(resolved[_MEMORY]),
        int(resolved[_POWER]),
        int(resolved[_THERMAL]),
    )
    require_local = bool(resolved[_LOCAL])
    rows = tuple(_resolved_row(row) for row in resolved[_CANDIDATES])
    assessments = tuple(_assess(row, limits, require_local) for row in rows)
    selected = _select(rows, assessments)
    feasible_count = sum(flag for flag, _reasons in assessments)
    if selected is None:
        status = _NONE
        selected_id = None
        quality = None
    else:
        status = _SELECTED
        selected_id = selected[0]
        quality = selected[1]
    flags = tuple(flag for flag, _reasons in assessments)
    reason_rows = tuple(reasons for _flag, reasons in assessments)
    evidence = route_evidence(
        status,
        feasible_count,
        selected_id,
        quality,
        require_local,
        limits,
        rows,
        reason_rows,
    )
    return RouteSelection(
        status=status,
        status_code=_STATUS_CODE[status],
        feasible_count=feasible_count,
        selected_id=selected_id,
        selected_quality=quality,
        route_ids=tuple(row[0] for row in rows),
        feasible_flags=flags,
        reason_rows=reason_rows,
        evidence=evidence,
        outputs=_outputs(status, feasible_count, flags, reason_rows, quality),
    )


def route_evidence(
    status: str,
    feasible_count: int,
    selected_id: str | None,
    quality: int | None,
    require_local: bool,
    limits: tuple[int, int, int, int],
    rows: tuple[_Row, ...],
    reason_rows: tuple[tuple[str, ...], ...],
) -> str:
    """Join the limits, locality rule, and each route assessment."""
    body = ";".join(
        _route_text(row, reasons) for row, reasons in zip(rows, reason_rows, strict=True)
    )
    shown_id = "" if selected_id is None else selected_id
    shown_quality = _NONE if quality is None else str(quality)
    limit_text = ",".join(str(item) for item in limits)
    local = 1 if require_local else 0
    return f"{status}|{feasible_count}|{shown_id}|{shown_quality}|{local}|{limit_text}|{body}"


def _route_text(row: _Row, reasons: tuple[str, ...]) -> str:
    route_id, quality, latency, memory, power, thermal, available, is_local = row
    resources = f"{latency},{memory},{power},{thermal}"
    flags = f"{1 if available else 0}:{1 if is_local else 0}"
    return f"{route_id}:{quality}:{resources}:{flags}:{','.join(reasons)}"


class _Missing:
    pass


_MISSING = _Missing()


def _candidates(value: Any) -> tuple[_Row, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "candidates is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "candidates rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "candidates requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "candidates requires a row")
    if len(value) > _CANDIDATE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "candidates exceeds its bound")
    parsed = tuple(_candidate(item) for item in value)
    ids = [route_id for route_id, *_rest in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate route id")
    return parsed


def _candidate(value: Any) -> _Row:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "candidates contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"candidates.{missing} is required")
        return _fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 8:
        raise ContractViolation("INVALID_PARAMETER", "candidates rows require eight fields")
    return _fields(
        {
            "route_id": value[0],
            "quality_bps": value[1],
            "latency_ms": value[2],
            "memory_mib": value[3],
            "peak_power_mw": value[4],
            "thermal_load_units": value[5],
            "available": value[6],
            "is_local": value[7],
        },
        allow_token=True,
    )


def _fields(value: Mapping[str, Any], allow_token: bool) -> _Row:
    return (
        _identifier(value["route_id"]),
        _integer(value["quality_bps"], "quality_bps", 0, _QUALITY_MAX, allow_token),
        _integer(value["latency_ms"], "latency_ms", 0, _RESOURCE_MAX, allow_token),
        _integer(value["memory_mib"], "memory_mib", 0, _RESOURCE_MAX, allow_token),
        _integer(value["peak_power_mw"], "peak_power_mw", 0, _RESOURCE_MAX, allow_token),
        _integer(value["thermal_load_units"], "thermal_load_units", 0, _THERMAL_MAX, allow_token),
        _flag(value["available"], "available", allow_token),
        _flag(value["is_local"], "is_local", allow_token),
    )


def _row_text(row: _Row) -> list[str]:
    route_id, quality, latency, memory, power, thermal, available, is_local = row
    return [
        route_id,
        str(quality),
        str(latency),
        str(memory),
        str(power),
        str(thermal),
        "true" if available else "false",
        "true" if is_local else "false",
    ]


def _resolved_row(row: Sequence[Any]) -> _Row:
    return _fields(
        {
            "route_id": row[0],
            "quality_bps": row[1],
            "latency_ms": row[2],
            "memory_mib": row[3],
            "peak_power_mw": row[4],
            "thermal_load_units": row[5],
            "available": row[6],
            "is_local": row[7],
        },
        allow_token=True,
    )


def _assess(row: _Row, limits: tuple[int, int, int, int], require_local: bool) -> tuple[int, tuple[str, ...]]:
    _route_id, _quality, latency, memory, power, thermal, available, is_local = row
    max_latency, max_memory, max_power, max_thermal = limits
    reasons: list[str] = []
    if not available:
        reasons.append("unavailable")
    if require_local and not is_local:
        reasons.append("locality_required")
    if latency > max_latency:
        reasons.append("latency_exceeded")
    if memory > max_memory:
        reasons.append("memory_exceeded")
    if power > max_power:
        reasons.append("peak_power_exceeded")
    if thermal > max_thermal:
        reasons.append("thermal_load_exceeded")
    return (0 if reasons else 1, tuple(reasons))


def _select(
    rows: tuple[_Row, ...],
    assessments: tuple[tuple[int, tuple[str, ...]], ...],
) -> tuple[str, int] | None:
    selected: tuple[str, int] | None = None
    for row, (feasible, _reasons) in zip(rows, assessments, strict=True):
        if not feasible:
            continue
        quality = row[1]
        if selected is None or quality > selected[1]:
            selected = (row[0], quality)
    return selected


def _integer(value: Any, name: str, low: int, high: int, allow_token: bool) -> int:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is int:
        number = value
    elif allow_token and _canonical(value) is not None:
        number = int(value)
    else:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if number < low or number > high:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return number


def _canonical(value: Any) -> int | None:
    if type(value) is not str or value == "" or not value.isdigit() or str(int(value)) != value:
        return None
    return int(value)


def _flag(value: Any, name: str, allow_token: bool) -> bool:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is bool:
        return value
    if allow_token and value in {"true", "false"}:
        return value == "true"
    raise ContractViolation("INVALID_PARAMETER", f"{name} requires a bool")


def _identifier(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "route_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "route_id requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "route_id must be 1 to 16 characters from A-Za-z0-9_-",
        )
    return value


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "candidate_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "candidate_count requires an int")
    if value != count:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "candidate_count does not match the supplied candidates",
        )


def _outputs(
    status: str,
    feasible_count: int,
    flags: tuple[int, ...],
    reason_rows: tuple[tuple[str, ...], ...],
    quality: int | None,
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (
            ScalarValue(state="finite", value=flag, unit="count"),
            *(
                ScalarValue(state="finite", value=1 if reason in reasons else 0, unit="count")
                for reason in _REASONS
            ),
        )
        for flag, reasons in zip(flags, reason_rows, strict=True)
    )
    if quality is None:
        quality_cell = ScalarValue(state="unavailable", reason_code=_NONE, unit="bps")
    else:
        quality_cell = ScalarValue(state="finite", value=quality, unit="bps")
    columns = ("feasible", *_REASONS)
    return (
        OutputValue(
            output_id="status",
            scalar=ScalarValue(state="finite", value=_STATUS_CODE[status], unit="count"),
        ),
        OutputValue(
            output_id="feasible_count",
            scalar=ScalarValue(state="finite", value=feasible_count, unit="count"),
        ),
        OutputValue(
            output_id="assessments",
            table=TablePayload(
                column_ids=columns,
                columns=tuple(
                    ColumnSpec(column_id=column_id, value_type="int", unit="count")
                    for column_id in columns
                ),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_CANDIDATE_MAX,
            ),
        ),
        OutputValue(
            output_id="selected_quality",
            table=TablePayload(
                column_ids=("selected_quality",),
                columns=(
                    ColumnSpec(
                        column_id="selected_quality",
                        value_type="tagged_scalar",
                        unit="bps",
                    ),
                ),
                rows=((quality_cell,),),
                total_count=1,
                truncated=False,
                row_limit=1,
            ),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == ROUTE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged route selection descriptor is missing")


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
