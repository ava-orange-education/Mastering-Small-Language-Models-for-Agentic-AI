"""Compute synthetic utility and utility per joule at one accounting boundary.

C18-M01, Chapter 18 section 1, pp. 419-422, and the solved exercise,
pp. 436-437, are the public references. The integer encoding, bounds, and
zero-energy representation are supplementary. The inputs are estimates.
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
from utm_lab.contracts.units import UTILITY_EXPERIMENT_ID

_DIMENSIONS = "dimensions"
_POWER = "average_power_mw"
_DURATION = "duration_ms"
_COUNT = "dimension_count"
_ROW_KEYS = ("dimension_id", "score_bps", "weight_bps")
_MIN_ROWS = 1
_MAX_ROWS = 8
_ID_MAX = 16
_BPS_MAX = 10_000
_TIME_MAX = 1_000_000
_UTILITY_DENOMINATOR = 100_000_000
_WEIGHT_SUM = 10_000
_JOULES_PER_MICROJOULE = 1_000_000
_ZERO_ENERGY = "zero_task_energy"
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)


class UtilityPerJoule(BaseModel):
    """Weighted utility, task energy, and efficiency at one boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dimension_ids: tuple[StrictStr, ...]
    products: tuple[StrictInt, ...]
    utility_numerator: StrictInt
    utility_denominator: StrictInt
    utility: float
    energy_uj: StrictInt
    energy_j: float
    efficiency_numerator: StrictInt
    efficiency_denominator: StrictInt
    utility_per_joule: float | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_utility_per_joule(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every dimension, including a zero weight, before a lease."""
    unknown = set(supplied) - {_DIMENSIONS, _POWER, _DURATION, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    dimensions = _dimensions(supplied.get(_DIMENSIONS, _MISSING))
    power = _bounded(supplied.get(_POWER, _MISSING), _POWER, 0, _TIME_MAX, allow_token=False)
    duration = _bounded(
        supplied.get(_DURATION, _MISSING),
        _DURATION,
        0,
        _TIME_MAX,
        allow_token=False,
    )
    if sum(weight for _dimension, _score, weight in dimensions) != _WEIGHT_SUM:
        raise ContractViolation("INVALID_PARAMETER", "weights must sum to 10000")
    _declared_count(supplied, len(dimensions))
    return _checked(
        experiment,
        {
            _DIMENSIONS: [_row_text(row) for row in dimensions],
            _POWER: power,
            _DURATION: duration,
            _COUNT: len(dimensions),
        },
    )


def estimate_utility_per_joule(raw: Mapping[str, Any] | None = None) -> UtilityPerJoule:
    """Resolve one synthetic task, then apply the source efficiency equation."""
    experiment = _descriptor()
    resolved = resolve_utility_per_joule(experiment, {} if raw is None else raw)
    return evaluate_utility_per_joule(resolved)


def evaluate_utility_per_joule(resolved: Mapping[str, Any]) -> UtilityPerJoule:
    """Score a task that has already passed validation."""
    dimensions = tuple(_resolved_dimension(row) for row in resolved[_DIMENSIONS])
    products = tuple(score * weight for _dimension, score, weight in dimensions)
    numerator = sum(products)
    utility = numerator / _UTILITY_DENOMINATOR
    energy_uj = int(resolved[_POWER]) * int(resolved[_DURATION])
    energy_j = energy_uj / _JOULES_PER_MICROJOULE
    if energy_uj == 0:
        efficiency_numerator = 0
        efficiency_denominator = 0
        efficiency = None
    else:
        efficiency_numerator = numerator
        efficiency_denominator = 100 * energy_uj
        efficiency = efficiency_numerator / efficiency_denominator
    evidence = utility_evidence(
        dimensions,
        products,
        numerator,
        utility,
        energy_uj,
        energy_j,
        efficiency,
        efficiency_numerator,
        efficiency_denominator,
    )
    return UtilityPerJoule(
        dimension_ids=tuple(dimension for dimension, _score, _weight in dimensions),
        products=products,
        utility_numerator=numerator,
        utility_denominator=_UTILITY_DENOMINATOR,
        utility=utility,
        energy_uj=energy_uj,
        energy_j=energy_j,
        efficiency_numerator=efficiency_numerator,
        efficiency_denominator=efficiency_denominator,
        utility_per_joule=efficiency,
        evidence=evidence,
        outputs=_outputs(
            products,
            numerator,
            utility,
            energy_uj,
            energy_j,
            efficiency,
            efficiency_numerator,
            efficiency_denominator,
        ),
    )


def utility_evidence(
    dimensions: tuple[tuple[str, int, int], ...],
    products: tuple[int, ...],
    numerator: int,
    utility: float,
    energy_uj: int,
    energy_j: float,
    efficiency: float | None,
    efficiency_numerator: int,
    efficiency_denominator: int,
) -> str:
    """Join the ordered products, energy, and utility per joule."""
    shown = _ZERO_ENERGY if efficiency is None else str(efficiency)
    body = ";".join(
        f"{dimension}:{product}"
        for (dimension, _score, _weight), product in zip(dimensions, products, strict=True)
    )
    return (
        f"{len(dimensions)}|{numerator}|{_UTILITY_DENOMINATOR}|{utility}|{energy_uj}|"
        f"{energy_j}|{shown}|{efficiency_numerator}|{efficiency_denominator}|{body}"
    )


class _Missing:
    pass


_MISSING = _Missing()


def _dimensions(value: Any) -> tuple[tuple[str, int, int], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "dimensions is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "dimensions rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "dimensions requires a list")
    if not _MIN_ROWS <= len(value) <= _MAX_ROWS:
        raise ContractViolation("INVALID_PARAMETER", "dimensions requires one to eight rows")
    parsed = tuple(_dimension(item) for item in value)
    ids = tuple(dimension for dimension, _score, _weight in parsed)
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate dimension id")
    return parsed


def _dimension(value: Any) -> tuple[str, int, int]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "dimensions contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"dimensions.{missing} is required")
        return _fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "dimensions rows require three fields")
    return _fields(
        {"dimension_id": value[0], "score_bps": value[1], "weight_bps": value[2]},
        allow_token=True,
    )


def _fields(value: Mapping[str, Any], allow_token: bool) -> tuple[str, int, int]:
    return (
        _identifier(value["dimension_id"]),
        _bounded(value["score_bps"], "score_bps", 0, _BPS_MAX, allow_token),
        _bounded(value["weight_bps"], "weight_bps", 0, _BPS_MAX, allow_token),
    )


def _row_text(row: tuple[str, int, int]) -> list[str]:
    dimension, score, weight = row
    return [dimension, str(score), str(weight)]


def _resolved_dimension(row: Sequence[Any]) -> tuple[str, int, int]:
    return _fields(
        {"dimension_id": row[0], "score_bps": row[1], "weight_bps": row[2]},
        allow_token=True,
    )


def _bounded(value: Any, name: str, low: int, high: int, allow_token: bool) -> int:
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


def _identifier(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "dimension_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "dimension_id requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "dimension_id must be 1 to 16 characters from A-Za-z0-9_-",
        )
    return value


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "dimension_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "dimension_count requires an int")
    if value != count:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "dimension_count does not match the supplied rows",
        )


def _efficiency(value: float | None) -> ScalarValue:
    if value is None:
        return ScalarValue(state="unavailable", reason_code=_ZERO_ENERGY, unit="1/J")
    return ScalarValue(state="finite", value=value, unit="1/J")


def _count(output_id: str, value: int, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _outputs(
    products: tuple[int, ...],
    numerator: int,
    utility: float,
    energy_uj: int,
    energy_j: float,
    efficiency: float | None,
    efficiency_numerator: int,
    efficiency_denominator: int,
) -> tuple[OutputValue, ...]:
    rows = tuple((ScalarValue(state="finite", value=product, unit="count"),) for product in products)
    return (
        _count("dimension_count", len(products), "count"),
        _count("utility_numerator", numerator, "count"),
        _count("utility_denominator", _UTILITY_DENOMINATOR, "count"),
        OutputValue(
            output_id="utility",
            scalar=ScalarValue(state="finite", value=utility, unit="utility"),
        ),
        _count("energy_uj", energy_uj, "uJ"),
        OutputValue(
            output_id="energy_j",
            scalar=ScalarValue(state="finite", value=energy_j, unit="J"),
        ),
        _count("efficiency_numerator", efficiency_numerator, "count"),
        _count("efficiency_denominator", efficiency_denominator, "count"),
        OutputValue(
            output_id="utility_per_joule",
            table=TablePayload(
                column_ids=("utility_per_joule",),
                columns=(
                    ColumnSpec(column_id="utility_per_joule", value_type="tagged_scalar", unit="1/J"),
                ),
                rows=((_efficiency(efficiency),),),
                total_count=1,
                truncated=False,
                row_limit=1,
            ),
        ),
        OutputValue(
            output_id="products",
            table=TablePayload(
                column_ids=("product",),
                columns=(ColumnSpec(column_id="product", value_type="int", unit="count"),),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_MAX_ROWS,
            ),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == UTILITY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged utility-per-joule descriptor is missing")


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
