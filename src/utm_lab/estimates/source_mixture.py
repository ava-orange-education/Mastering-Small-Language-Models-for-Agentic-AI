"""Source-mixture probabilities and largest-remainder budget planning.

Positive-mass sources receive weights n_i**alpha. Alpha 0 uses exact unit
weights and alpha 1 uses exact integer masses. Interior alpha uses binary64
powering, then fractions.Fraction of that binary64 value. Zero-mass sources
receive probability, quota, and allocation zero.

Ideal quotas are N * p_i. Integer counts use the largest-remainder method on
those exact rationals: floor first, then one extra unit for the largest
remainders, breaking exact ties by the earliest input index. The counts are
planned allocations. The budget may exceed the supplied mass. This plan does
not draw tokens or exhaust sources.

Ideal quotas and the integer apportionment are supplementary to C04-M04.
"""

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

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
from utm_lab.contracts.units import SOURCE_MIXTURE_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_SOURCES = 8
_MAX_MASS = 32
_MAX_TOTAL = 32
_MAX_BUDGET = 128
_MAX_WORK = 32
_MAX_OPERAND_BITS = 50
_SERIALIZED_CELL_BYTES = 100
_SERIALIZED_OVERHEAD_BYTES = 2_000
_MAX_SERIALIZED_BYTES = 7_000
_BINARY_MANTISSA_ALLOWANCE = 40
_LABEL = "deterministic source-mixture probabilities and integer budget plan"
_DERIVED_KEYS = ("source_count",)
_RECORDED_ASSUMPTIONS = (
    "Positive-mass weights are n_i**alpha. Alpha 0 uses exact unit weights.",
    "Alpha 1 uses exact integer masses. Interior alpha uses binary64 powering.",
    "Zero-mass sources receive probability, quota, and allocation zero.",
    "p_i = w_i / sum(w_j) and quota_i = N * p_i, in the original source order.",
    "Floors and remainder order use Fraction values, not displayed rounding.",
    "Largest remainder gives one extra unit to the greatest remainders.",
    "Exact remainder ties break toward the earliest input index.",
    "Zero-mass sources are ineligible for an extra unit. sum(count_i) = N.",
    "Each count is the floor or ceiling of its exact quota and is nonnegative.",
    "Counts are planned allocations. The budget may exceed the supplied mass.",
    "The plan does not draw tokens and does not exhaust sources.",
    "Ideal quotas and integer apportionment are supplementary to C04-M04.",
    (
        "Bounds: 8 sources; mass 32; aggregate mass 32; budget 128; "
        "work is source_count * max(mass), at most 32; "
        "endpoint operand bits are the exact quota numerator and denominator lengths, "
        "and interior operand bits are 40 + budget.bit_length() + 2 * source_count, "
        "at most 50; serialized bytes are (4 * sources + budget // 4) * 100 + 2000, "
        "at most 7000."
    ),
)


class SourceMixtureResult(BaseModel):
    """Probabilities, ideal quotas, and planned integer allocations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    masses: tuple[int, ...]
    alpha: float
    budget: StrictInt
    probabilities: tuple[float, ...]
    quotas: tuple[float, ...]
    counts: tuple[int, ...]
    positive_count: StrictInt
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_source_mixture(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and bound the request before any powering or apportionment."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    _present_fields(supplied)
    resolved = _checked(experiment, supplied)
    masses = _masses(resolved["masses"])
    alpha = _alpha(resolved["alpha"])
    budget = _budget(resolved["budget"])
    _bounds(masses, alpha, budget)
    if claimed["source_count"] is not None and claimed["source_count"] != len(masses):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "source_count does not match the supplied masses",
        )
    resolved["masses"] = masses
    resolved["alpha"] = alpha
    resolved["budget"] = budget
    resolved["source_count"] = len(masses)
    return _checked(experiment, resolved)


def estimate_source_mixture(
    raw: Mapping[str, Any] | None = None,
) -> SourceMixtureResult:
    """Validate a source list, then plan its integer allocation."""
    experiment = _descriptor()
    resolved = resolve_source_mixture(experiment, {} if raw is None else raw)
    return _plan(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == SOURCE_MIXTURE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged source-mixture descriptor is missing")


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


def _present_fields(supplied: Mapping[str, Any]) -> None:
    if "masses" in supplied:
        _masses(supplied["masses"])
    if "alpha" in supplied:
        _alpha(supplied["alpha"])
    if "budget" in supplied:
        _budget(supplied["budget"])


def _masses(value: object) -> tuple[int, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "masses rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "masses requires a list")
    masses: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "masses must be integers")
        if item < 0:
            raise ContractViolation("INVALID_PARAMETER", "masses must be nonnegative")
        masses.append(item)
    if not any(mass > 0 for mass in masses):
        raise ContractViolation("INVALID_PARAMETER", "masses requires a positive source")
    return tuple(masses)


def _alpha(value: object) -> float:
    if type(value) is not float:
        raise ContractViolation("INVALID_PARAMETER", "alpha requires a float")
    if not math.isfinite(value):
        raise ContractViolation("INVALID_PARAMETER", "alpha rejects nonfinite values")
    if value < 0.0 or value > 1.0:
        raise ContractViolation("INVALID_PARAMETER", "alpha is outside [0, 1]")
    return value


def _budget(value: object) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "budget requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", "budget must be nonnegative")
    return value


def _bounds(masses: Sequence[int], alpha: float, budget: int) -> None:
    if len(masses) > _MAX_SOURCES:
        raise ContractViolation("INVALID_PARAMETER", "source count exceeds the declared bound")
    if any(mass > _MAX_MASS for mass in masses):
        raise ContractViolation("INVALID_PARAMETER", "mass exceeds the declared bound")
    if sum(masses) > _MAX_TOTAL:
        raise ContractViolation("INVALID_PARAMETER", "aggregate mass exceeds the declared bound")
    if budget > _MAX_BUDGET:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "planning budget exceeds the declared bound",
        )
    if _work(masses) > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "mixture work exceeds the declared bound")
    if _operand_bits(masses, alpha, budget) > _MAX_OPERAND_BITS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "rational operand size exceeds the declared bound",
        )
    if _serialized_bytes(len(masses), budget) > _MAX_SERIALIZED_BYTES:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized mixture plan exceeds the declared bound",
        )


def _work(masses: Sequence[int]) -> int:
    return len(masses) * max(masses)


def _operand_bits(masses: Sequence[int], alpha: float, budget: int) -> int:
    if alpha != 0.0 and alpha != 1.0:
        return _BINARY_MANTISSA_ALLOWANCE + budget.bit_length() + 2 * len(masses)
    return _endpoint_bits(masses, alpha, budget)


def _endpoint_bits(masses: Sequence[int], alpha: float, budget: int) -> int:
    weights = _endpoint_weights(masses, alpha)
    total = sum(weights, start=Fraction(0))
    best = 0
    for weight in weights:
        quota = Fraction(budget) * weight / total
        best = max(best, quota.numerator.bit_length(), quota.denominator.bit_length())
    return best


def _endpoint_weights(masses: Sequence[int], alpha: float) -> tuple[Fraction, ...]:
    weights: list[Fraction] = []
    for mass in masses:
        if mass == 0:
            weights.append(Fraction(0))
        elif alpha == 0.0:
            weights.append(Fraction(1))
        else:
            weights.append(Fraction(mass))
    return tuple(weights)


def _serialized_bytes(source_count: int, budget: int) -> int:
    elements = 4 * source_count + budget // 4
    return elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES


def _plan(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> SourceMixtureResult:
    masses = tuple(resolved["masses"])
    alpha = resolved["alpha"]
    budget = resolved["budget"]
    weights = _weights(masses, alpha)
    total = sum(weights, start=Fraction(0))
    quotas = tuple(Fraction(budget) * weight / total for weight in weights)
    counts = _allocate(masses, quotas, budget)
    probabilities = tuple(float(weight / total) for weight in weights)
    displayed = tuple(float(quota) for quota in quotas)
    return SourceMixtureResult(
        masses=masses,
        alpha=alpha,
        budget=budget,
        probabilities=probabilities,
        quotas=displayed,
        counts=counts,
        positive_count=sum(mass > 0 for mass in masses),
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(masses, probabilities, displayed, counts, alpha, budget),
    )


def _weights(masses: Sequence[int], alpha: float) -> tuple[Fraction, ...]:
    if alpha == 0.0 or alpha == 1.0:
        return _endpoint_weights(masses, alpha)
    return tuple(
        Fraction(0) if mass == 0 else _binary_weight(mass, alpha) for mass in masses
    )


def _binary_weight(mass: int, alpha: float) -> Fraction:
    return Fraction(float(mass) ** alpha)


def _allocate(
    masses: Sequence[int],
    quotas: Sequence[Fraction],
    budget: int,
) -> tuple[int, ...]:
    floors = [math.floor(quota) for quota in quotas]
    remainders = [quota - floor for quota, floor in zip(quotas, floors, strict=True)]
    remaining = budget - sum(floors)
    eligible = [index for index, mass in enumerate(masses) if mass > 0]
    eligible.sort(key=lambda index: (-remainders[index], index))
    counts = floors[:]
    for index in eligible[:remaining]:
        counts[index] += 1
    return tuple(counts)


def _outputs(
    masses: Sequence[int],
    probabilities: Sequence[float],
    quotas: Sequence[float],
    counts: Sequence[int],
    alpha: float,
    budget: int,
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=masses[index], unit="count"),
            ScalarValue(state="finite", value=probabilities[index], unit="probability"),
            ScalarValue(state="finite", value=quotas[index], unit="count"),
            ScalarValue(state="finite", value=counts[index], unit="count"),
        )
        for index in range(len(masses))
    )
    return (
        _table(
            "source_plan",
            ("source_index", "mass", "probability", "quota", "allocation"),
            ("int", "int", "finite_float", "finite_float", "int"),
            rows,
        ),
        _count("source_count", len(masses)),
        _count("positive_count", sum(mass > 0 for mass in masses)),
        _count("budget", budget),
        _float("alpha", alpha),
    )


def _float(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=None),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
