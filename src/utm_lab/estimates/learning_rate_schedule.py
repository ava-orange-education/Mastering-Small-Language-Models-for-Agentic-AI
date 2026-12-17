"""Linear warmup and cosine learning-rate diagnostic.

t is a zero-based schedule coordinate on [0, T], including both endpoints.
When W > 0 and t <= W, the rate is eta_max * (t/W). Otherwise it is the cosine
decay from eta_max at t=W to eta_min at t=T. W=0 skips warmup. W=T is warmup
only. Configured endpoints are returned exactly, and a zero denominator is
never evaluated. Only the requested coordinates are computed.

Arithmetic is IEEE-754 binary64. C04-M05, p. 103 is the public reference.
"""

import math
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
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import SCHEDULE_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_TOTAL = 64
_MAX_WARMUP = 32
_MAX_RATE = 4.0
_MAX_QUERIES = 12
_MAX_WORK = 24
_SERIALIZED_CELL_BYTES = 100
_SERIALIZED_OVERHEAD_BYTES = 2_000
_MAX_SERIALIZED_BYTES = 7_000
_LABEL = "deterministic linear warmup and cosine learning-rate diagnostic"
_DERIVED_KEYS = ("query_count",)
_NO_WARMUP = "no_warmup"
_WARMUP_ONLY = "warmup_only"
_WARMUP_COSINE = "warmup_cosine"
_RECORDED_ASSUMPTIONS = (
    "t is a zero-based coordinate on [0, T], including both endpoints.",
    "When W > 0 and t <= W, eta(t) = eta_max * (t/W).",
    "Otherwise eta(t) = eta_min + 0.5*(eta_max-eta_min)*(1 + cos(pi*(t-W)/(T-W))).",
    "W=0 starts at eta_max. W=T finishes at eta_max. 0<W<T finishes at eta_min.",
    "Configured endpoints are exact. A zero denominator is not evaluated.",
    "Only requested steps are evaluated, in the supplied order, including duplicates.",
    "Arithmetic is IEEE-754 binary64.",
    (
        "Bounds: T at most 64; W at most 32; rate magnitude at most 4; "
        "12 queries; work is queries * T.bit_length(), at most 24; "
        "serialized bytes are (2 * queries + int(eta_max * 8)) * 100 + 2000, "
        "at most 7000."
    ),
)


class LearningRateResult(BaseModel):
    """Learning rates for the requested schedule coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_steps: StrictInt
    warmup_steps: StrictInt
    eta_min: float
    eta_max: float
    steps: tuple[int, ...]
    rates: tuple[float, ...]
    policy: StrictStr
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_learning_rate_schedule(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and bound the request before any schedule evaluation."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    _present_fields(supplied)
    resolved = _checked(experiment, supplied)
    total = _total(resolved["total_steps"])
    warmup = _warmup(resolved["warmup_steps"], total)
    eta_min = _rate("eta_min", resolved["eta_min"])
    eta_max = _rate("eta_max", resolved["eta_max"])
    if eta_min > eta_max:
        raise ContractViolation("INVALID_PARAMETER", "eta_min exceeds eta_max")
    steps = _steps(resolved["steps"], total)
    _bounds(total, warmup, eta_min, eta_max, steps)
    if claimed["query_count"] is not None and claimed["query_count"] != len(steps):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "query_count does not match the supplied steps",
        )
    resolved["total_steps"] = total
    resolved["warmup_steps"] = warmup
    resolved["eta_min"] = eta_min
    resolved["eta_max"] = eta_max
    resolved["steps"] = steps
    resolved["query_count"] = len(steps)
    return _checked(experiment, resolved)


def estimate_learning_rate_schedule(
    raw: Mapping[str, Any] | None = None,
) -> LearningRateResult:
    """Validate a schedule request, then evaluate only its query steps."""
    experiment = _descriptor()
    resolved = resolve_learning_rate_schedule(experiment, {} if raw is None else raw)
    return _evaluate(experiment, resolved)


def learning_rate(
    step: int,
    total_steps: int,
    warmup_steps: int,
    eta_min: float,
    eta_max: float,
) -> float:
    """Return one binary64 learning rate, with configured endpoints exact."""
    if warmup_steps > 0 and step <= warmup_steps:
        if step == 0:
            return 0.0
        if step == warmup_steps:
            return eta_max
        return eta_max * (step / warmup_steps)
    if step == total_steps:
        return eta_min
    if step == warmup_steps:
        return eta_max
    span = total_steps - warmup_steps
    decay = math.cos(math.pi * (step - warmup_steps) / span)
    return eta_min + 0.5 * (eta_max - eta_min) * (1.0 + decay)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == SCHEDULE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged learning-rate descriptor is missing")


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
    total = supplied.get("total_steps")
    if "total_steps" in supplied:
        total = _total(supplied["total_steps"])
    if "warmup_steps" in supplied and isinstance(total, int) and total > 0:
        _warmup(supplied["warmup_steps"], total)
    elif "warmup_steps" in supplied:
        _nonnegative_int("warmup_steps", supplied["warmup_steps"])
    if "eta_min" in supplied:
        _rate("eta_min", supplied["eta_min"])
    if "eta_max" in supplied:
        _rate("eta_max", supplied["eta_max"])
    if "steps" in supplied:
        limit = total if isinstance(total, int) and total > 0 else None
        _steps(supplied["steps"], limit)


def _total(value: object) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "total_steps requires an int")
    if value <= 0:
        raise ContractViolation("INVALID_PARAMETER", "total_steps must be positive")
    return value


def _nonnegative_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", f"{name} must be nonnegative")
    return value


def _warmup(value: object, total_steps: int) -> int:
    warmup = _nonnegative_int("warmup_steps", value)
    if warmup > total_steps:
        raise ContractViolation("INVALID_PARAMETER", "warmup_steps exceeds total_steps")
    return warmup


def _rate(name: str, value: object) -> float:
    if type(value) is not float:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a float")
    if not math.isfinite(value):
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects nonfinite values")
    if value < 0.0:
        raise ContractViolation("INVALID_PARAMETER", f"{name} must be nonnegative")
    return value


def _steps(value: object, total_steps: int | None) -> tuple[int, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "steps rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "steps requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "steps must be nonempty")
    steps: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "steps must be integers")
        if total_steps is not None and (item < 0 or item > total_steps):
            raise ContractViolation("INVALID_PARAMETER", "steps are outside [0, T]")
        steps.append(item)
    return tuple(steps)


def _bounds(
    total_steps: int,
    warmup_steps: int,
    eta_min: float,
    eta_max: float,
    steps: Sequence[int],
) -> None:
    if total_steps > _MAX_TOTAL:
        raise ContractViolation("INVALID_PARAMETER", "total steps exceed the declared bound")
    if warmup_steps > _MAX_WARMUP:
        raise ContractViolation("INVALID_PARAMETER", "warmup steps exceed the declared bound")
    if eta_min > _MAX_RATE or eta_max > _MAX_RATE:
        raise ContractViolation("INVALID_PARAMETER", "rate magnitude exceeds the declared bound")
    if len(steps) > _MAX_QUERIES:
        raise ContractViolation("INVALID_PARAMETER", "query count exceeds the declared bound")
    if _work(total_steps, len(steps)) > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "schedule work exceeds the declared bound")
    if _serialized_bytes(len(steps), eta_max) > _MAX_SERIALIZED_BYTES:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized schedule exceeds the declared bound",
        )


def _work(total_steps: int, query_count: int) -> int:
    return query_count * total_steps.bit_length()


def _serialized_bytes(query_count: int, eta_max: float) -> int:
    elements = 2 * query_count + int(eta_max * 8)
    return elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES


def _policy(total_steps: int, warmup_steps: int) -> str:
    if warmup_steps == 0:
        return _NO_WARMUP
    if warmup_steps == total_steps:
        return _WARMUP_ONLY
    return _WARMUP_COSINE


def _evaluate(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> LearningRateResult:
    total = resolved["total_steps"]
    warmup = resolved["warmup_steps"]
    eta_min = resolved["eta_min"]
    eta_max = resolved["eta_max"]
    steps = tuple(resolved["steps"])
    rates = tuple(learning_rate(step, total, warmup, eta_min, eta_max) for step in steps)
    return LearningRateResult(
        total_steps=total,
        warmup_steps=warmup,
        eta_min=eta_min,
        eta_max=eta_max,
        steps=steps,
        rates=rates,
        policy=_policy(total, warmup),
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(total, warmup, steps, rates),
    )


def _outputs(
    total_steps: int,
    warmup_steps: int,
    steps: Sequence[int],
    rates: Sequence[float],
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (
            ScalarValue(state="finite", value=step, unit="step"),
            ScalarValue(state="finite", value=rate, unit="rate"),
        )
        for step, rate in zip(steps, rates, strict=True)
    )
    return (
        _table(
            "schedule",
            ("step", "learning_rate"),
            ("int", "finite_float"),
            rows,
        ),
        _count("total_steps", total_steps),
        _count("warmup_steps", warmup_steps),
        _count("query_count", len(steps)),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
