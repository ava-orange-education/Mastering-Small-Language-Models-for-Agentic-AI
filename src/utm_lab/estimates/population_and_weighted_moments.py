"""Compare population and mass-weighted moments of one supplied list.

AC-M06 and AC-M07, Appendix C section 3, pp. 505-506, are the public
references. Finite input caps, basis-point encoding, reduced rational
reporting, and the side-by-side comparison are supplementary. Variance
uses each summary's own mean and is reported in squared input units.
"""

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import MOMENTS_EXPERIMENT_ID

COMPARISON_TOLERANCE = 1e-12
_VALUES = "values"
_MASSES = "masses_bps"
_COUNT = "observation_count"
_UNIT = 10_000
_LENGTH_MAX = 8
_VALUE_MIN = -100
_VALUE_MAX = 100
_KNOWN = {_VALUES, _MASSES, _COUNT}
_Ratio = tuple[int, int]


class PopulationMoments(BaseModel):
    """Population and distribution moments for one ordered sample."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    values: tuple[StrictInt, ...]
    masses_bps: tuple[StrictInt, ...]
    count: StrictInt
    population_mean: tuple[StrictInt, StrictInt]
    population_variance: tuple[StrictInt, StrictInt]
    population_standard_deviation: StrictFloat
    distribution_mean: tuple[StrictInt, StrictInt]
    distribution_variance: tuple[StrictInt, StrictInt]
    distribution_standard_deviation: StrictFloat
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_population_moments(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the supplied observations before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    values = _values(supplied.get(_VALUES, _MISSING))
    masses = _masses(supplied.get(_MASSES, _MISSING))
    if len(values) != len(masses):
        raise ContractViolation("INVALID_PARAMETER", "values and masses_bps differ in length")
    if sum(masses) != _UNIT:
        raise ContractViolation("INVALID_PARAMETER", "masses_bps does not total 10000")
    _declared(supplied, len(values))
    return _checked(
        experiment,
        {_VALUES: list(values), _MASSES: list(masses), _COUNT: len(values)},
    )


def estimate_population_moments(raw: Mapping[str, Any] | None = None) -> PopulationMoments:
    """Resolve one sample, then score both weighting conventions."""
    experiment = _descriptor()
    resolved = resolve_population_moments(experiment, {} if raw is None else raw)
    return evaluate_population_moments(resolved)


def evaluate_population_moments(resolved: Mapping[str, Any]) -> PopulationMoments:
    """Read observations that have already passed validation."""
    values = tuple(int(item) for item in resolved[_VALUES])
    masses = tuple(int(item) for item in resolved[_MASSES])
    population_mean, population_variance = _population(values)
    distribution_mean, distribution_variance = _distribution(values, masses)
    population_spread = _spread(population_variance)
    distribution_spread = _spread(distribution_variance)
    evidence = population_evidence(
        values,
        masses,
        population_mean,
        population_variance,
        population_spread,
        distribution_mean,
        distribution_variance,
        distribution_spread,
    )
    return PopulationMoments(
        values=values,
        masses_bps=masses,
        count=len(values),
        population_mean=_pair(population_mean),
        population_variance=_pair(population_variance),
        population_standard_deviation=population_spread,
        distribution_mean=_pair(distribution_mean),
        distribution_variance=_pair(distribution_variance),
        distribution_standard_deviation=distribution_spread,
        evidence=evidence,
        outputs=_outputs(
            values,
            masses,
            population_mean,
            population_variance,
            population_spread,
            distribution_mean,
            distribution_variance,
            distribution_spread,
        ),
    )


def population_evidence(
    values: tuple[int, ...],
    masses: tuple[int, ...],
    population_mean: Fraction,
    population_variance: Fraction,
    population_spread: float,
    distribution_mean: Fraction,
    distribution_variance: Fraction,
    distribution_spread: float,
) -> str:
    """Join the ordered pairs and both moment summaries."""
    pairs = ";".join(
        f"{value}:{mass}" for value, mass in zip(values, masses, strict=True)
    )
    return (
        f"{pairs}|{len(values)}|population|{_text(population_mean)}|{_text(population_variance)}|"
        f"{population_spread}|distribution|{_text(distribution_mean)}|"
        f"{_text(distribution_variance)}|{distribution_spread}"
    )


def _population(values: tuple[int, ...]) -> tuple[Fraction, Fraction]:
    count = len(values)
    mean = Fraction(sum(values), count)
    second = sum((Fraction(item) - mean) ** 2 for item in values)
    return mean, second / count


def _distribution(values: tuple[int, ...], masses: tuple[int, ...]) -> tuple[Fraction, Fraction]:
    weighted = sum(mass * value for value, mass in zip(values, masses, strict=True))
    mean = Fraction(weighted, _UNIT)
    variance = sum(
        Fraction(mass, _UNIT) * (Fraction(value) - mean) ** 2
        for value, mass in zip(values, masses, strict=True)
    )
    return mean, variance


def _spread(variance: Fraction) -> float:
    return math.sqrt(variance.numerator) / math.sqrt(variance.denominator)


def _pair(value: Fraction) -> _Ratio:
    return (value.numerator, value.denominator)


def _text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


class _Missing:
    pass


_MISSING = _Missing()


def _values(value: Any) -> tuple[int, ...]:
    return _list(value, _VALUES, _VALUE_MIN, _VALUE_MAX, "the value domain")


def _masses(value: Any) -> tuple[int, ...]:
    return _list(value, _MASSES, 0, _UNIT, "the basis-point domain")


def _list(value: Any, key: str, low: int, high: int, domain: str) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects an empty list")
    if len(value) > _LENGTH_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds its bound")
    return tuple(_item(item, key, low, high, domain) for item in value)


def _item(value: Any, key: str, low: int, high: int, domain: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < low or value > high:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside {domain}")
    return value


def _declared(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "observation_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "observation_count requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", "observation_count does not match the values")


def _count(value: int) -> OutputValue:
    return OutputValue(
        output_id="count",
        scalar=ScalarValue(state="finite", value=value, unit="1"),
    )


def _spread_output(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="1"),
    )


def _observations(values: tuple[int, ...], masses: tuple[int, ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="index", value_type="int", unit="1"),
        ColumnSpec(column_id="value", value_type="int", unit="1"),
        ColumnSpec(column_id="mass_bps", value_type="int", unit="bps"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="1"),
            ScalarValue(state="finite", value=item, unit="1"),
            ScalarValue(state="finite", value=mass, unit="bps"),
        )
        for index, (item, mass) in enumerate(zip(values, masses, strict=True))
    )
    return OutputValue(
        output_id="observations",
        table=TablePayload(
            column_ids=("index", "value", "mass_bps"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_LENGTH_MAX,
        ),
    )


def _rational(output_id: str, value: Fraction) -> OutputValue:
    columns = (
        ColumnSpec(column_id="numerator", value_type="int", unit="1"),
        ColumnSpec(column_id="denominator", value_type="int", unit="1"),
    )
    row = (
        ScalarValue(state="finite", value=value.numerator, unit="1"),
        ScalarValue(state="finite", value=value.denominator, unit="1"),
    )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=("numerator", "denominator"),
            columns=columns,
            rows=(row,),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _outputs(
    values: tuple[int, ...],
    masses: tuple[int, ...],
    population_mean: Fraction,
    population_variance: Fraction,
    population_spread: float,
    distribution_mean: Fraction,
    distribution_variance: Fraction,
    distribution_spread: float,
) -> tuple[OutputValue, ...]:
    return (
        _observations(values, masses),
        _count(len(values)),
        _rational("population_mean", population_mean),
        _rational("population_variance", population_variance),
        _spread_output("population_standard_deviation", population_spread),
        _rational("distribution_mean", distribution_mean),
        _rational("distribution_variance", distribution_variance),
        _spread_output("distribution_standard_deviation", distribution_spread),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == MOMENTS_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged population moments descriptor is missing")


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
