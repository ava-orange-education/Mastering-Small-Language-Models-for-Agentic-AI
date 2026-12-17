"""Select the highest-utility feasible policy from one synthetic fixture.

C16-M02, p. 374, is the public reference. Candidate enumeration, integer
units, inclusive limits, and declaration-order tie resolution are
supplementary. The result does not execute or authorize a policy.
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
from utm_lab.contracts.units import SELECTION_EXPERIMENT_ID

_COST = "max_cost_units"
_LATENCY = "max_latency_ms"
_RISK = "max_risk_units"
_CANDIDATES = "candidates"
_COUNT = "candidate_count"
_ROW_KEYS = (
    "policy_id",
    "utility_units",
    "cost_units",
    "latency_ms",
    "risk_units",
    "passes_required_gate",
)
_CANDIDATE_MAX = 8
_ID_MAX = 16
_BUDGET_MAX = 10_000
_UTILITY_MAX = 10_000
_REASONS = (
    "required_gate_failed",
    "cost_exceeded",
    "latency_exceeded",
    "risk_exceeded",
)
_SELECTED = "selected"
_NONE = "no_feasible_policy"
_STATUS_CODE = {_SELECTED: 1, _NONE: 2}
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)
_ROW_LIMIT = 8


class PolicySelection(BaseModel):
    """Ordered feasibility assessments and the declaration-order selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: StrictStr
    status_code: StrictInt
    feasible_count: StrictInt
    selected_id: StrictStr | None
    selected_utility: StrictInt | None
    policy_ids: tuple[StrictStr, ...]
    feasible_flags: tuple[StrictInt, ...]
    reason_rows: tuple[tuple[StrictStr, ...], ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_policy_selection(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every budget and candidate before a lease."""
    unknown = set(supplied) - {_COST, _LATENCY, _RISK, _CANDIDATES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    cost = _budget(supplied, _COST)
    latency = _budget(supplied, _LATENCY)
    risk = _budget(supplied, _RISK)
    candidates = _candidates(supplied.get(_CANDIDATES, _MISSING))
    _declared_count(supplied, len(candidates))
    return _checked(
        experiment,
        {
            _COST: cost,
            _LATENCY: latency,
            _RISK: risk,
            _CANDIDATES: [_row_text(row) for row in candidates],
            _COUNT: len(candidates),
        },
    )


def estimate_policy_selection(raw: Mapping[str, Any] | None = None) -> PolicySelection:
    """Resolve one fixture, then select its highest feasible utility."""
    experiment = _descriptor()
    resolved = resolve_policy_selection(experiment, {} if raw is None else raw)
    return evaluate_policy_selection(resolved)


def evaluate_policy_selection(resolved: Mapping[str, Any]) -> PolicySelection:
    """Select from a fixture that has already passed validation."""
    budgets = (resolved[_COST], resolved[_LATENCY], resolved[_RISK])
    rows = tuple(_resolved_row(row) for row in resolved[_CANDIDATES])
    assessments = tuple(_assess(row, budgets) for row in rows)
    selected = _select(rows, assessments)
    feasible_count = sum(flag for flag, _reasons in assessments)
    if selected is None:
        status = _NONE
        selected_id = None
        utility = None
    else:
        status = _SELECTED
        selected_id = selected[0]
        utility = selected[1]
    flags = tuple(flag for flag, _reasons in assessments)
    reason_rows = tuple(reasons for _flag, reasons in assessments)
    evidence = selection_evidence(
        status,
        feasible_count,
        selected_id,
        utility,
        rows,
        reason_rows,
    )
    return PolicySelection(
        status=status,
        status_code=_STATUS_CODE[status],
        feasible_count=feasible_count,
        selected_id=selected_id,
        selected_utility=utility,
        policy_ids=tuple(row[0] for row in rows),
        feasible_flags=flags,
        reason_rows=reason_rows,
        evidence=evidence,
        outputs=_outputs(status, feasible_count, flags, reason_rows, utility),
    )


def selection_evidence(
    status: str,
    feasible_count: int,
    selected_id: str | None,
    utility: int | None,
    rows: tuple[tuple[str, int, int, int, int, bool], ...],
    reason_rows: tuple[tuple[str, ...], ...],
) -> str:
    """Join the selection with each candidate's reasons in fixed order."""
    body = ",".join(
        f"{row[0]}:{1 if not reasons else 0}:{','.join(reasons)}"
        for row, reasons in zip(rows, reason_rows, strict=True)
    )
    shown_id = "" if selected_id is None else selected_id
    shown_utility = _NONE if utility is None else str(utility)
    return f"{status}|{feasible_count}|{shown_id}|{shown_utility}|{body}"


class _Missing:
    pass


_MISSING = _Missing()


def _budget(supplied: Mapping[str, Any], key: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    return _integer(supplied[key], key, 0, _BUDGET_MAX, allow_token=False)


def _candidates(value: Any) -> tuple[tuple[str, int, int, int, int, bool], ...]:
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
    ids = [policy_id for policy_id, *_rest in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate policy id")
    return parsed


def _candidate(value: Any) -> tuple[str, int, int, int, int, bool]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "candidates contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"candidates.{missing} is required")
        return _fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 6:
        raise ContractViolation("INVALID_PARAMETER", "candidates rows require six fields")
    return _fields(
        {
            "policy_id": value[0],
            "utility_units": value[1],
            "cost_units": value[2],
            "latency_ms": value[3],
            "risk_units": value[4],
            "passes_required_gate": value[5],
        },
        allow_token=True,
    )


def _fields(value: Mapping[str, Any], allow_token: bool) -> tuple[str, int, int, int, int, bool]:
    return (
        _identifier(value["policy_id"]),
        _integer(value["utility_units"], "utility_units", -_UTILITY_MAX, _UTILITY_MAX, allow_token),
        _integer(value["cost_units"], "cost_units", 0, _BUDGET_MAX, allow_token),
        _integer(value["latency_ms"], "latency_ms", 0, _BUDGET_MAX, allow_token),
        _integer(value["risk_units"], "risk_units", 0, _BUDGET_MAX, allow_token),
        _flag(value["passes_required_gate"], allow_token),
    )


def _row_text(row: tuple[str, int, int, int, int, bool]) -> list[str]:
    policy_id, utility, cost, latency, risk, gate = row
    return [policy_id, str(utility), str(cost), str(latency), str(risk), "true" if gate else "false"]


def _resolved_row(row: Sequence[Any]) -> tuple[str, int, int, int, int, bool]:
    return _fields(
        {
            "policy_id": row[0],
            "utility_units": row[1],
            "cost_units": row[2],
            "latency_ms": row[3],
            "risk_units": row[4],
            "passes_required_gate": row[5],
        },
        allow_token=True,
    )


def _assess(
    row: tuple[str, int, int, int, int, bool],
    budgets: tuple[int, int, int],
) -> tuple[int, tuple[str, ...]]:
    _policy_id, _utility, cost, latency, risk, gate = row
    max_cost, max_latency, max_risk = budgets
    reasons: list[str] = []
    if not gate:
        reasons.append("required_gate_failed")
    if cost > max_cost:
        reasons.append("cost_exceeded")
    if latency > max_latency:
        reasons.append("latency_exceeded")
    if risk > max_risk:
        reasons.append("risk_exceeded")
    return (0 if reasons else 1, tuple(reasons))


def _select(
    rows: tuple[tuple[str, int, int, int, int, bool], ...],
    assessments: tuple[tuple[int, tuple[str, ...]], ...],
) -> tuple[str, int] | None:
    selected: tuple[str, int] | None = None
    for row, (feasible, _reasons) in zip(rows, assessments, strict=True):
        if not feasible:
            continue
        utility = row[1]
        if selected is None or utility > selected[1]:
            selected = (row[0], utility)
    return selected


def _integer(value: Any, name: str, low: int, high: int, allow_token: bool) -> int:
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
    if type(value) is not str or value == "":
        return None
    body = value[1:] if value[0] == "-" else value
    if body == "" or not body.isdigit() or str(int(value)) != value:
        return None
    return int(value)


def _flag(value: Any, allow_token: bool) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "passes_required_gate rejects explicit null")
    if type(value) is bool:
        return value
    if allow_token and value in {"true", "false"}:
        return value == "true"
    raise ContractViolation("INVALID_PARAMETER", "passes_required_gate requires a bool")


def _identifier(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "policy_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "policy_id requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "policy_id must be 1 to 16 characters from A-Za-z0-9_-",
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
    utility: int | None,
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
    if utility is None:
        utility_cell = ScalarValue(state="unavailable", reason_code=_NONE, unit="count")
    else:
        utility_cell = ScalarValue(state="finite", value=utility, unit="count")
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
                column_ids=("feasible", *_REASONS),
                columns=tuple(
                    ColumnSpec(column_id=column_id, value_type="int", unit="count")
                    for column_id in ("feasible", *_REASONS)
                ),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_ROW_LIMIT,
            ),
        ),
        OutputValue(
            output_id="selected_utility",
            table=TablePayload(
                column_ids=("selected_utility",),
                columns=(
                    ColumnSpec(
                        column_id="selected_utility",
                        value_type="tagged_scalar",
                        unit="count",
                    ),
                ),
                rows=((utility_cell,),),
                total_count=1,
                truncated=False,
                row_limit=1,
            ),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == SELECTION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged policy selection descriptor is missing")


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
