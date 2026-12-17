"""Compare synthetic hardware designs on a common penalty scale.

C18-M07, p. 431, and the solved exercise, p. 437, are the public references.
The integer encoding, bounds, admissibility flag, Pareto frontier, and tie
rule are supplementary. Lower penalties are better.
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
from utm_lab.contracts.units import HARDWARE_EXPERIMENT_ID

_WEIGHTS = "weights_bps"
_DESIGNS = "designs"
_COUNT = "design_count"
_WEIGHT_KEYS = ("latency", "energy", "memory", "reliability_penalty")
_ROW_KEYS = ("design_id", *_WEIGHT_KEYS, "admissible")
_WEIGHT_MAX = 10_000
_PENALTY_MAX = 100
_DESIGN_MAX = 8
_ID_MAX = 16
_DENOMINATOR = 10_000
_SELECTED = "selected"
_NONE = "no_admissible_design"
_STATUS_CODE = {_SELECTED: 1, _NONE: 2}
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)
_Design = tuple[str, tuple[int, int, int, int], bool]


class HardwareTradeoff(BaseModel):
    """Diagnostic scores, the admissible frontier, and one selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: StrictStr
    status_code: StrictInt
    design_ids: tuple[StrictStr, ...]
    terms: tuple[tuple[StrictInt, StrictInt, StrictInt, StrictInt], ...]
    numerators: tuple[StrictInt, ...]
    objectives: tuple[float, ...]
    frontier_ids: tuple[StrictStr, ...]
    selected_id: StrictStr | None
    selected_numerator: StrictInt | None
    selected_objective: float | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_hardware_tradeoff(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every weight and design before a lease."""
    unknown = set(supplied) - {_WEIGHTS, _DESIGNS, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    weights = _weights(supplied.get(_WEIGHTS, _MISSING))
    designs = _designs(supplied.get(_DESIGNS, _MISSING))
    if sum(weights) != _DENOMINATOR:
        raise ContractViolation("INVALID_PARAMETER", "weights must sum to 10000")
    _declared_count(supplied, len(designs))
    return _checked(
        experiment,
        {
            _WEIGHTS: list(weights),
            _DESIGNS: [_row_text(row) for row in designs],
            _COUNT: len(designs),
        },
    )


def estimate_hardware_tradeoff(raw: Mapping[str, Any] | None = None) -> HardwareTradeoff:
    """Resolve one design set, then score and filter its frontier."""
    experiment = _descriptor()
    resolved = resolve_hardware_tradeoff(experiment, {} if raw is None else raw)
    return evaluate_hardware_tradeoff(resolved)


def evaluate_hardware_tradeoff(resolved: Mapping[str, Any]) -> HardwareTradeoff:
    """Score a fixture that has already passed validation."""
    weights = tuple(int(value) for value in resolved[_WEIGHTS])
    designs = tuple(_resolved_design(row) for row in resolved[_DESIGNS])
    terms = tuple(
        tuple(penalty * weight for penalty, weight in zip(penalties, weights, strict=True))
        for _design, penalties, _admissible in designs
    )
    numerators = tuple(sum(row) for row in terms)
    objectives = tuple(numerator / _DENOMINATOR for numerator in numerators)
    frontier = _frontier(designs)
    selected = _select(frontier, numerators)
    if selected is None:
        status = _NONE
        selected_id = None
        selected_numerator = None
        selected_objective = None
    else:
        status = _SELECTED
        selected_id = designs[selected][0]
        selected_numerator = numerators[selected]
        selected_objective = objectives[selected]
    frontier_ids = tuple(designs[index][0] for index in frontier)
    evidence = tradeoff_evidence(
        status,
        selected_id,
        selected_numerator,
        selected_objective,
        frontier_ids,
        numerators,
        objectives,
        terms,
    )
    return HardwareTradeoff(
        status=status,
        status_code=_STATUS_CODE[status],
        design_ids=tuple(design for design, _penalties, _admissible in designs),
        terms=terms,
        numerators=numerators,
        objectives=objectives,
        frontier_ids=frontier_ids,
        selected_id=selected_id,
        selected_numerator=selected_numerator,
        selected_objective=selected_objective,
        evidence=evidence,
        outputs=_outputs(
            status,
            numerators,
            objectives,
            terms,
            frontier,
            selected_objective,
        ),
    )


def tradeoff_evidence(
    status: str,
    selected_id: str | None,
    selected_numerator: int | None,
    selected_objective: float | None,
    frontier_ids: tuple[str, ...],
    numerators: tuple[int, ...],
    objectives: tuple[float, ...],
    terms: tuple[tuple[int, int, int, int], ...],
) -> str:
    """Join the frontier and the ordered diagnostic scores."""
    shown_id = "" if selected_id is None else selected_id
    shown_numerator = _NONE if selected_numerator is None else str(selected_numerator)
    shown_objective = _NONE if selected_objective is None else str(selected_objective)
    term_body = ";".join(",".join(str(term) for term in row) for row in terms)
    return (
        f"{status}|{shown_id}|{shown_numerator}|{shown_objective}|{','.join(frontier_ids)}|"
        f"{';'.join(str(value) for value in numerators)}|"
        f"{';'.join(str(value) for value in objectives)}|{term_body}"
    )


class _Missing:
    pass


_MISSING = _Missing()


def _weights(value: Any) -> tuple[int, int, int, int]:
    parsed = _components(value, _WEIGHTS, _WEIGHT_KEYS, _WEIGHT_MAX)
    return (parsed[0], parsed[1], parsed[2], parsed[3])


def _components(value: Any, name: str, keys: tuple[str, ...], high: int) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if isinstance(value, Mapping):
        unknown = set(value) - set(keys)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", f"{name} contains an unknown key")
        if any(key not in value for key in keys):
            missing = next(key for key in keys if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"{name}.{missing} is required")
        return tuple(_integer(value[key], f"{name}.{key}", high, allow_token=False) for key in keys)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != len(keys):
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires {len(keys)} fields")
    return tuple(
        _integer(item, f"{name}.{key}", high, allow_token=True)
        for key, item in zip(keys, value, strict=True)
    )


def _designs(value: Any) -> tuple[_Design, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "designs is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "designs rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "designs requires a list")
    if not 1 <= len(value) <= _DESIGN_MAX:
        raise ContractViolation("INVALID_PARAMETER", "designs requires one to eight rows")
    parsed = tuple(_design(item) for item in value)
    ids = [design for design, _penalties, _admissible in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate design id")
    return parsed


def _design(value: Any) -> _Design:
    if isinstance(value, Mapping):
        return _fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 6:
        raise ContractViolation("INVALID_PARAMETER", "designs rows require six fields")
    return _fields(
        {
            "design_id": value[0],
            "latency": value[1],
            "energy": value[2],
            "memory": value[3],
            "reliability_penalty": value[4],
            "admissible": value[5],
        },
        allow_token=True,
    )


def _fields(value: Mapping[str, Any], allow_token: bool) -> _Design:
    unknown = set(value) - set(_ROW_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "designs contains an unknown key")
    if any(key not in value for key in _ROW_KEYS):
        missing = next(key for key in _ROW_KEYS if key not in value)
        raise ContractViolation("INVALID_PARAMETER", f"designs.{missing} is required")
    penalties = tuple(
        _integer(value[key], key, _PENALTY_MAX, allow_token) for key in _WEIGHT_KEYS
    )
    return (
        _identifier(value["design_id"]),
        (penalties[0], penalties[1], penalties[2], penalties[3]),
        _flag(value["admissible"], allow_token),
    )


def _row_text(row: _Design) -> list[str]:
    design, penalties, admissible = row
    return [
        design,
        *(str(penalty) for penalty in penalties),
        "true" if admissible else "false",
    ]


def _resolved_design(row: Sequence[Any]) -> _Design:
    return _fields(
        {
            "design_id": row[0],
            "latency": row[1],
            "energy": row[2],
            "memory": row[3],
            "reliability_penalty": row[4],
            "admissible": row[5],
        },
        allow_token=True,
    )


def _frontier(designs: tuple[_Design, ...]) -> tuple[int, ...]:
    admissible = tuple(index for index, row in enumerate(designs) if row[2])
    kept: list[int] = []
    for index in admissible:
        penalties = designs[index][1]
        dominated = any(
            _dominates(designs[other][1], penalties) for other in admissible if other != index
        )
        if not dominated:
            kept.append(index)
    return tuple(kept)


def _dominates(left: tuple[int, int, int, int], right: tuple[int, int, int, int]) -> bool:
    return all(item <= other for item, other in zip(left, right, strict=True)) and any(
        item < other for item, other in zip(left, right, strict=True)
    )


def _select(frontier: tuple[int, ...], numerators: tuple[int, ...]) -> int | None:
    selected: int | None = None
    for index in frontier:
        if selected is None or numerators[index] < numerators[selected]:
            selected = index
    return selected


def _integer(value: Any, name: str, high: int, allow_token: bool) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is int:
        number = value
    elif allow_token and _canonical(value) is not None:
        number = int(value)
    else:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if number < 0 or number > high:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return number


def _canonical(value: Any) -> int | None:
    if type(value) is not str or value == "" or not value.isdigit() or str(int(value)) != value:
        return None
    return int(value)


def _flag(value: Any, allow_token: bool) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "admissible rejects explicit null")
    if type(value) is bool:
        return value
    if allow_token and value in {"true", "false"}:
        return value == "true"
    raise ContractViolation("INVALID_PARAMETER", "admissible requires a bool")


def _identifier(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "design_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "design_id requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "design_id must be 1 to 16 characters from A-Za-z0-9_-",
        )
    return value


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "design_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "design_count requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", "design_count does not match the supplied rows")


def _cell(value: Any, unit: str) -> ScalarValue:
    return ScalarValue(state="finite", value=value, unit=unit)


def _outputs(
    status: str,
    numerators: tuple[int, ...],
    objectives: tuple[float, ...],
    terms: tuple[tuple[int, int, int, int], ...],
    frontier: tuple[int, ...],
    selected_objective: float | None,
) -> tuple[OutputValue, ...]:
    frontier_names = set(frontier)
    if selected_objective is None:
        selected = ScalarValue(state="unavailable", reason_code=_NONE, unit="score")
    else:
        selected = _cell(selected_objective, "score")
    return (
        OutputValue(
            output_id="status",
            scalar=_cell(_STATUS_CODE[status], "count"),
        ),
        OutputValue(
            output_id="design_count",
            scalar=_cell(len(numerators), "count"),
        ),
        OutputValue(
            output_id="numerators",
            table=TablePayload(
                column_ids=("numerator",),
                columns=(ColumnSpec(column_id="numerator", value_type="int", unit="count"),),
                rows=tuple((_cell(value, "count"),) for value in numerators),
                total_count=len(numerators),
                truncated=False,
                row_limit=_DESIGN_MAX,
            ),
        ),
        OutputValue(
            output_id="objectives",
            table=TablePayload(
                column_ids=("objective",),
                columns=(ColumnSpec(column_id="objective", value_type="finite_float", unit="score"),),
                rows=tuple((_cell(value, "score"),) for value in objectives),
                total_count=len(objectives),
                truncated=False,
                row_limit=_DESIGN_MAX,
            ),
        ),
        OutputValue(
            output_id="terms",
            table=TablePayload(
                column_ids=_WEIGHT_KEYS,
                columns=tuple(
                    ColumnSpec(column_id=key, value_type="int", unit="count") for key in _WEIGHT_KEYS
                ),
                rows=tuple(tuple(_cell(term, "count") for term in row) for row in terms),
                total_count=len(terms),
                truncated=False,
                row_limit=_DESIGN_MAX,
            ),
        ),
        OutputValue(
            output_id="frontier",
            table=TablePayload(
                column_ids=("frontier",),
                columns=(ColumnSpec(column_id="frontier", value_type="int", unit="count"),),
                rows=tuple(
                    (_cell(1 if index in frontier_names else 0, "count"),)
                    for index in range(len(numerators))
                ),
                total_count=len(numerators),
                truncated=False,
                row_limit=_DESIGN_MAX,
            ),
        ),
        OutputValue(
            output_id="selected_objective",
            table=TablePayload(
                column_ids=("selected_objective",),
                columns=(
                    ColumnSpec(
                        column_id="selected_objective",
                        value_type="tagged_scalar",
                        unit="score",
                    ),
                ),
                rows=((selected,),),
                total_count=1,
                truncated=False,
                row_limit=1,
            ),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == HARDWARE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged hardware tradeoff descriptor is missing")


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
