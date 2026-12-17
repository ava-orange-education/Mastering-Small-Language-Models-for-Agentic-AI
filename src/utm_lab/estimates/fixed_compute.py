"""Analytical fixed-compute allocation under a constant-k model.

The relation is C = k * N * D. Sweep token counts and intersection coordinates
use IEEE-754 binary64. Positive comparisons use relative tolerance 1e-12 and
absolute tolerance 0. This module does not register a handler.
"""

import math
import sys
from collections.abc import Mapping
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
from utm_lab.contracts.units import FIXED_COMPUTE_EXPERIMENT_ID

_MAX_SWEEP_LENGTH = 32
_MAX_PARAMETER_COUNT = 10**18
_FLOAT_MAX = sys.float_info.max
_RELATIVE_TOLERANCE = 1e-12
_ABSOLUTE_TOLERANCE = 0
_LABEL = "analytical fixed-compute allocation estimate"
_RECORDED_ASSUMPTIONS = (
    "C is compute in FLOPs, k is FLOPs per parameter-token, N is a parameter count, and D is tokens.",
    "The ratio r is tokens per parameter. The intersection is the continuous N and D at that ratio.",
    (
        "Arithmetic is IEEE-754 binary64. Positive comparisons use relative tolerance "
        f"{_RELATIVE_TOLERANCE} and absolute tolerance {_ABSOLUTE_TOLERANCE}."
    ),
    (
        "The supported domain is positive finite C and k at most "
        f"{_FLOAT_MAX}, integer N from 1 through {_MAX_PARAMETER_COUNT}, "
        f"and 1 to {_MAX_SWEEP_LENGTH} sweep entries."
    ),
    "The constant-k intersection is not an empirical optimum or a training-performance claim.",
)


class FixedComputeEstimate(BaseModel):
    """Ordered sweep and an optional continuous intersection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    parameter_counts: tuple[StrictInt, ...]
    training_tokens: tuple[StrictFloat, ...]
    intersection_parameter_count: StrictFloat | None = None
    intersection_training_tokens: StrictFloat | None = None
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_fixed_compute(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one allocation request and reject it before any output record exists."""
    supplied = dict(raw)
    claimed = supplied.pop("sweep_count", None)
    if "sweep_count" in raw and type(claimed) is not int:
        raise ContractViolation("INVALID_PARAMETER", "sweep_count requires an int")
    resolved = resolve_parameters(
        experiment.parameter_specs,
        supplied,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )
    resolved = validate_resolved_parameters(
        experiment.parameter_specs,
        resolved,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )
    counts = _parameter_counts(resolved["parameter_counts"])
    if claimed is not None and claimed != len(counts):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "sweep count does not match the supplied parameter counts",
        )
    resolved["parameter_counts"] = counts
    resolved["sweep_count"] = len(counts)
    _allocations(resolved)
    return validate_resolved_parameters(
        experiment.parameter_specs,
        resolved,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )


def estimate_fixed_compute(raw: Mapping[str, Any] | None = None) -> FixedComputeEstimate:
    """Validate raw or already resolved inputs, then estimate."""
    experiment = _descriptor()
    resolved = resolve_fixed_compute(experiment, {} if raw is None else raw)
    counts, tokens, intersection = _allocations(resolved)
    rows = tuple(
        (
            ScalarValue(state="finite", value=count, unit="parameters"),
            ScalarValue(state="finite", value=token_count, unit="tokens"),
        )
        for count, token_count in zip(counts, tokens, strict=True)
    )
    outputs: list[OutputValue] = [
        OutputValue(
            output_id="allocation_sweep",
            table=TablePayload(
                column_ids=("parameter_count", "training_tokens"),
                columns=(
                    ColumnSpec(
                        column_id="parameter_count",
                        value_type="int",
                        unit="parameters",
                    ),
                    ColumnSpec(
                        column_id="training_tokens",
                        value_type="finite_float",
                        unit="tokens",
                    ),
                ),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_MAX_SWEEP_LENGTH,
            ),
        )
    ]
    intersection_n = None
    intersection_d = None
    if intersection is not None:
        intersection_n, intersection_d = intersection
        outputs.append(_float_output("intersection_parameter_count", intersection_n, "parameters"))
        outputs.append(_float_output("intersection_training_tokens", intersection_d, "tokens"))
    return FixedComputeEstimate(
        parameter_counts=counts,
        training_tokens=tokens,
        intersection_parameter_count=intersection_n,
        intersection_training_tokens=intersection_d,
        assumptions=_assumptions(experiment.assumptions),
        outputs=tuple(outputs),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == FIXED_COMPUTE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged fixed-compute descriptor is missing")


def _parameter_counts(value: object) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise ContractViolation("INVALID_PARAMETER", "parameter_counts requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "sweep must be nonempty")
    if len(value) > _MAX_SWEEP_LENGTH:
        raise ContractViolation("INVALID_PARAMETER", "sweep exceeds its length bound")
    counts: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "sweep entries must be integers")
        if item < 1 or item > _MAX_PARAMETER_COUNT:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "parameter count is outside the supported domain",
            )
        counts.append(item)
    return tuple(counts)


def _allocations(
    resolved: Mapping[str, Any],
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, float] | None]:
    compute = _positive_float(resolved["compute_flops"], "compute_flops")
    flops_per = _positive_float(
        resolved["flops_per_parameter_token"],
        "flops_per_parameter_token",
    )
    counts = _parameter_counts(resolved["parameter_counts"])
    tokens = tuple(_training_tokens(compute, flops_per, count) for count in counts)
    if "tokens_per_parameter" not in resolved:
        return counts, tokens, None
    ratio = _positive_float(resolved["tokens_per_parameter"], "tokens_per_parameter")
    return counts, tokens, _intersection(compute, flops_per, ratio)


def _positive_float(value: object, key: str) -> float:
    if type(value) is not float or not math.isfinite(value) or value <= 0 or value > _FLOAT_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the supported domain")
    return value


def _training_tokens(compute: float, flops_per: float, count: int) -> float:
    denominator = flops_per * float(count)
    return _positive_quotient(compute, denominator)


def _intersection(compute: float, flops_per: float, ratio: float) -> tuple[float, float]:
    denominator = flops_per * ratio
    quotient = _positive_quotient(compute, denominator)
    parameter_count = math.sqrt(quotient)
    if not math.isfinite(parameter_count) or parameter_count <= 0:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "allocation arithmetic is outside the supported domain",
        )
    tokens = ratio * parameter_count
    if tokens == 0.0:
        raise ContractViolation("INVALID_PARAMETER", "allocation arithmetic underflowed to zero")
    if not math.isfinite(tokens) or tokens <= 0:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "allocation arithmetic is outside the supported domain",
        )
    return parameter_count, tokens


def _positive_quotient(numerator: float, denominator: float) -> float:
    if not math.isfinite(denominator) or denominator <= 0:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "allocation arithmetic is outside the supported domain",
        )
    quotient = numerator / denominator
    if quotient == 0.0:
        raise ContractViolation("INVALID_PARAMETER", "allocation arithmetic underflowed to zero")
    if not math.isfinite(quotient) or quotient <= 0:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "allocation arithmetic is outside the supported domain",
        )
    return quotient


def _float_output(output_id: str, value: float, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
