"""Analytical expected cascade cost for mutually exclusive final routes.

Each route cost is a complete path, including earlier stages and human review.
The estimator does not add separate stage or review charges. Shares are exact
rational basis-point fractions. Emitted expectations are the nearest binary64
values. Positive comparisons use relative tolerance 1e-12 and absolute tolerance 0.
"""

import math
import sys
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, Literal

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
from utm_lab.contracts.text import assert_public_text
from utm_lab.contracts.units import CASCADE_EXPERIMENT_ID

_MAX_ROUTES = 32
_MAX_ROUTE_ID = 10**9
_MAX_VOLUME = 10**12
_BASIS_POINT_TOTAL = 10_000
_FLOAT_MAX = sys.float_info.max
_LABEL = "analytical expected cascade cost"
_RECORDED_ASSUMPTIONS = (
    "Final routes are mutually exclusive and exhaustive.",
    "Each complete-path cost includes earlier stages and human review where applicable.",
    "The estimator uses that complete cost directly and does not add separate stage or review charges.",
    "share = basis_points / 10000. Expected route count = volume * share.",
    "Expected cost per request = sum(share * complete_path_cost). Expected total = volume * that cost.",
    "Results are analytical expectations. Zero volume keeps the per-request expectation of the route mix.",
    (
        "Shares are exact rationals. Outputs are the nearest IEEE-754 binary64 values. "
        "Positive comparisons use relative tolerance 1e-12 and absolute tolerance 0."
    ),
)


class CascadeCostEstimate(BaseModel):
    """Expected route counts and cascade cost in the declared unit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    route_ids: tuple[StrictInt, ...]
    expected_route_counts: tuple[StrictFloat, ...]
    expected_cost_per_request: StrictFloat
    expected_total_cost: StrictFloat
    cost_unit: StrictStr
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_cascade_cost(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one cascade request before any output record is created."""
    supplied = dict(raw)
    claimed = supplied.pop("route_count", None)
    if "route_count" in raw and type(claimed) is not int:
        raise ContractViolation("INVALID_PARAMETER", "route_count requires an int")
    resolved = _checked(experiment, supplied)
    _volume, _unit, routes = _routes(resolved)
    if claimed is not None and claimed != len(routes):
        raise ContractViolation("INVALID_PARAMETER", "route count does not match the supplied routes")
    resolved["route_ids"] = tuple(route[0] for route in routes)
    resolved["basis_points"] = tuple(route[1] for route in routes)
    resolved["complete_path_costs"] = tuple(route[2] for route in routes)
    resolved["route_count"] = len(routes)
    _expectations(_volume, routes)
    return _checked(experiment, resolved)


def estimate_cascade_cost(raw: Mapping[str, Any] | None = None) -> CascadeCostEstimate:
    """Validate raw or already resolved inputs, then estimate."""
    experiment = _descriptor()
    resolved = resolve_cascade_cost(experiment, {} if raw is None else raw)
    volume, unit, routes = _routes(resolved)
    counts, per_request, total = _expectations(volume, routes)
    per_unit = f"{unit} per request"
    assert_public_text(per_unit, "unit")
    rows = tuple(
        (
            ScalarValue(state="finite", value=route_id, unit="route"),
            ScalarValue(state="finite", value=count, unit="requests"),
        )
        for (route_id, _points, _cost), count in zip(routes, counts, strict=True)
    )
    outputs = (
        OutputValue(
            output_id="expected_route_counts",
            table=TablePayload(
                column_ids=("route_id", "expected_request_count"),
                columns=(
                    ColumnSpec(column_id="route_id", value_type="int", unit="route"),
                    ColumnSpec(
                        column_id="expected_request_count",
                        value_type="finite_float",
                        unit="requests",
                    ),
                ),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_MAX_ROUTES,
            ),
        ),
        _scalar("expected_cost_per_request", per_request, per_unit),
        _scalar("expected_total_cost", total, unit),
    )
    return CascadeCostEstimate(
        route_ids=tuple(route[0] for route in routes),
        expected_route_counts=counts,
        expected_cost_per_request=per_request,
        expected_total_cost=total,
        cost_unit=unit,
        assumptions=_assumptions(experiment.assumptions),
        outputs=outputs,
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CASCADE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged cascade-cost descriptor is missing")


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


def _routes(
    resolved: Mapping[str, Any],
) -> tuple[int, str, tuple[tuple[int, int, float], ...]]:
    volume = resolved["request_volume"]
    if type(volume) is not int or volume < 0 or volume > _MAX_VOLUME:
        raise ContractViolation("INVALID_PARAMETER", "request volume is outside the supported domain")
    unit = resolved["cost_unit"]
    if type(unit) is not str or not unit.strip():
        raise ContractViolation("INVALID_PARAMETER", "cost unit is required")
    assert_public_text(unit, "cost_unit")
    identifiers = _integers(resolved["route_ids"], "route_ids", 1, _MAX_ROUTE_ID)
    points = _integers(resolved["basis_points"], "basis_points", 0, _BASIS_POINT_TOTAL)
    costs = _costs(resolved["complete_path_costs"])
    if not identifiers:
        raise ContractViolation("INVALID_PARAMETER", "route set must be nonempty")
    if len(identifiers) > _MAX_ROUTES:
        raise ContractViolation("INVALID_PARAMETER", "route set exceeds its length bound")
    if len(points) != len(identifiers) or len(costs) != len(identifiers):
        raise ContractViolation("INVALID_PARAMETER", "route fields must have equal lengths")
    if len(set(identifiers)) != len(identifiers):
        raise ContractViolation("INVALID_PARAMETER", "route identifiers must be unique")
    if sum(points) != _BASIS_POINT_TOTAL:
        raise ContractViolation("INVALID_PARAMETER", "basis points must sum to 10000")
    return volume, unit, tuple(zip(identifiers, points, costs, strict=True))


def _integers(value: object, key: str, low: int, high: int) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a list")
    items: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} entries must be integers")
        if item < low or item > high:
            raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the supported domain")
        items.append(item)
    return tuple(items)


def _costs(value: object) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise ContractViolation("INVALID_PARAMETER", "complete_path_costs requires a list")
    costs: list[float] = []
    for item in value:
        if type(item) is not float or not math.isfinite(item) or item < 0 or item > _FLOAT_MAX:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "complete path cost is outside the supported domain",
            )
        costs.append(item)
    return tuple(costs)


def _expectations(
    volume: int,
    routes: tuple[tuple[int, int, float], ...],
) -> tuple[tuple[float, ...], float, float]:
    per_request = Fraction(0)
    counts: list[float] = []
    for _route_id, points, cost in routes:
        share = Fraction(points, _BASIS_POINT_TOTAL)
        counts.append(_nearest(Fraction(volume) * share))
        per_request += share * Fraction(cost)
    return tuple(counts), _nearest(per_request), _nearest(Fraction(volume) * per_request)


def _nearest(value: Fraction) -> float:
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", "cascade arithmetic is outside the supported domain")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "cascade arithmetic is outside the supported domain",
        ) from exc
    if value > 0 and number == 0.0:
        raise ContractViolation("INVALID_PARAMETER", "cascade arithmetic underflowed to zero")
    if not math.isfinite(number):
        raise ContractViolation("INVALID_PARAMETER", "cascade arithmetic is outside the supported domain")
    return number


def _scalar(output_id: str, value: float, unit: str) -> OutputValue:
    return OutputValue(output_id=output_id, scalar=ScalarValue(state="finite", value=value, unit=unit))


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
