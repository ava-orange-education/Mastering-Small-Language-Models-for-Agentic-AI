"""Additive capacity of homogeneous workers at a synthetic arrival rate.

C12-M03, p. 291, and the exercise on pp. 298-299 are the public references.
The basis-point target and the exact minimum-worker calculations are
supplementary. Rates are synthetic requests per second.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import WORKER_EXPERIMENT_ID

_BASIS = 10_000
_MAX_ARRIVAL = 64
_MAX_SERVICE = 32
_MAX_WORKERS = 32
_MAX_TARGET = 9_999
_MAX_CAPACITY = 128
_MAX_SCALED = 1_000_000
_MAX_DENOMINATOR = 100_000
_MAX_SERIAL = 10
_SUPPLIED_KEYS = (
    "arrival_rate",
    "service_rate_per_worker",
    "worker_count",
    "target_utilization_bps",
)


class WorkerCapacityEstimate(BaseModel):
    """Capacity, utilization, stability, and both exact worker minima."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arrival_rate: StrictInt
    service_rate_per_worker: StrictInt
    worker_count: StrictInt
    target_utilization_bps: StrictInt
    capacity: StrictInt
    utilization: StrictFloat
    stable: StrictBool
    target_met: StrictBool
    strict_minimum_workers: StrictInt
    target_minimum_workers: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_worker_capacity(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate magnitudes and products before a lease or a handler runs."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    arrival = _field(supplied, "arrival_rate", 0, _MAX_ARRIVAL)
    service = _field(supplied, "service_rate_per_worker", 1, _MAX_SERVICE)
    workers = _field(supplied, "worker_count", 1, _MAX_WORKERS)
    target = _field(supplied, "target_utilization_bps", 1, _MAX_TARGET)
    capacity = workers * service
    if capacity > _MAX_CAPACITY:
        raise ContractViolation("INVALID_PARAMETER", "capacity exceeds the declared bound")
    if _BASIS * arrival > _MAX_SCALED or target * capacity > _MAX_SCALED:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "intermediate product exceeds the declared bound",
        )
    if service * target > _MAX_DENOMINATOR:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "service-target product exceeds the declared bound",
        )
    estimate = evaluate_worker_capacity(arrival, service, workers, target)
    if serialized_size(estimate) > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized output exceeds the declared bound",
        )
    return _checked(
        experiment,
        {
            "arrival_rate": arrival,
            "service_rate_per_worker": service,
            "worker_count": workers,
            "target_utilization_bps": target,
        },
    )


def estimate_worker_capacity(raw: Mapping[str, Any] | None = None) -> WorkerCapacityEstimate:
    """Resolve one request, then return its additive capacity estimate."""
    experiment = _descriptor()
    resolved = resolve_worker_capacity(experiment, {} if raw is None else raw)
    estimate = evaluate_worker_capacity(
        resolved["arrival_rate"],
        resolved["service_rate_per_worker"],
        resolved["worker_count"],
        resolved["target_utilization_bps"],
    )
    return estimate.model_copy(update={"outputs": _outputs(estimate)})


def evaluate_worker_capacity(
    arrival_rate: int,
    service_rate_per_worker: int,
    worker_count: int,
    target_utilization_bps: int,
) -> WorkerCapacityEstimate:
    """Compare arrival with additive capacity and both exact worker minima."""
    capacity = worker_count * service_rate_per_worker
    denominator = service_rate_per_worker * target_utilization_bps
    target_minimum = max(1, _ceil_div(_BASIS * arrival_rate, denominator))
    return WorkerCapacityEstimate(
        arrival_rate=arrival_rate,
        service_rate_per_worker=service_rate_per_worker,
        worker_count=worker_count,
        target_utilization_bps=target_utilization_bps,
        capacity=capacity,
        utilization=arrival_rate / capacity,
        stable=arrival_rate < capacity,
        target_met=_BASIS * arrival_rate <= target_utilization_bps * capacity,
        strict_minimum_workers=arrival_rate // service_rate_per_worker + 1,
        target_minimum_workers=target_minimum,
        outputs=(),
    )


def serialized_size(estimate: WorkerCapacityEstimate) -> int:
    """Count digits in capacity and both minima, plus the two flags."""
    return (
        _digits(estimate.capacity)
        + _digits(estimate.strict_minimum_workers)
        + _digits(estimate.target_minimum_workers)
        + 2
    )


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _field(supplied: Mapping[str, Any], key: str, low: int, high: int) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < low or value > high:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the declared range")
    return value


def _digits(value: int) -> int:
    if value == 0:
        return 1
    return len(str(abs(value)))


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == WORKER_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged worker capacity descriptor is missing")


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


def _outputs(estimate: WorkerCapacityEstimate) -> tuple[OutputValue, ...]:
    return (
        _count("capacity", estimate.capacity, "rps"),
        OutputValue(
            output_id="utilization",
            scalar=ScalarValue(state="finite", value=estimate.utilization, unit="ratio"),
        ),
        _count("stable", 1 if estimate.stable else 0, "count"),
        _count("target_met", 1 if estimate.target_met else 0, "count"),
        _count("strict_minimum_workers", estimate.strict_minimum_workers, "count"),
        _count("target_minimum_workers", estimate.target_minimum_workers, "count"),
    )


def _count(output_id: str, value: int, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )
