"""Deterministic token-row LayerNorm and RMSNorm.

Requests are bounded before either normalization primitive runs. Arithmetic is
IEEE-754 binary64. LayerNorm variance is the population variance, and epsilon
stays inside the square root for both variants.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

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
from utm_lab.contracts.units import NORMALIZATION_EXPERIMENT_ID
from utm_lab.estimates import normalization
from utm_lab.estimates.causal_attention import _count, _indexed_table, _table

_MAX_ROWS = 8
_MAX_WIDTH = 8
_MAX_ABS_ELEMENT = 1_000_000.0
_MIN_EPSILON = 1e-6
_MAX_EPSILON = 1_000_000.0
_MAX_INPUT_ELEMENTS = 24
_MAX_WORK = 72
_MAX_OUTPUT_ELEMENTS = 32
_SERIALIZED_CELL_BYTES = 400
_SERIALIZED_OVERHEAD_BYTES = 8_192
_MAX_SERIALIZED_BYTES = 20_992
_VARIANTS = ("layer_norm", "rms_norm")
_LABEL = "deterministic token-row normalization"
_DERIVED_KEYS = ("token_count", "model_dimension")
_RECORDED_ASSUMPTIONS = (
    "Each row is normalized independently with the same gamma and epsilon.",
    "LayerNorm uses the population variance, mean((x - mean)**2), and y = gamma * (x - mean) / sqrt(variance + eps) + beta.",
    "The population variance of the pre-affine LayerNorm row is var/(var+eps). That identity applies before gamma and beta.",
    "RMSNorm is the derived variant without beta: y = gamma * x / sqrt(mean(x**2) + eps). A supplied beta is rejected.",
    "Epsilon stays inside the square root. Results are deterministic reference calculations.",
    "Arithmetic is IEEE-754 binary64. Approximate comparisons use relative tolerance 1e-12 and absolute tolerance 1e-12.",
    (
        "Bounds: at most 8 rows and width 8; absolute entries at most 1000000; epsilon from "
        "1e-6 through 1000000; at most 24 input elements; work 4*n*d + 2*n at most 72; "
        "output elements, including the [n,d] result and per-row statistics, at most 32; "
        "serialized estimate at most 20992 bytes."
    ),
)


class TokenNormalizationResult(BaseModel):
    """Normalized rows and the statistics belonging to the selected variant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: Literal["layer_norm", "rms_norm"]
    output: tuple[tuple[float, ...], ...]
    means: tuple[float, ...] = ()
    variances: tuple[float, ...] = ()
    mean_squares: tuple[float, ...] = ()
    denominators: tuple[float, ...]
    epsilon: float
    token_count: StrictInt
    model_dimension: StrictInt
    evidence_kind: Literal["analytical"] = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_token_normalization(experiment: ExperimentDescriptor, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve one normalization request before normalizing a row."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    _reject_variant_beta(raw)
    if "epsilon" in supplied:
        supplied["epsilon"] = _epsilon(supplied["epsilon"])
    resolved = _checked(experiment, supplied)
    variant = resolved["variant"]
    matrix = _matrix(resolved["x"], "x")
    gamma = _vector(resolved["gamma"], "gamma")
    beta = _vector(resolved["beta"], "beta") if variant == "layer_norm" else None
    width = _shape(matrix, gamma, beta)
    token_count = len(matrix)
    for name, size in zip(_DERIVED_KEYS, (token_count, width), strict=True):
        if claimed[name] is not None and claimed[name] != size:
            raise ContractViolation("INVALID_PARAMETER", f"{name} does not match the supplied matrix")
        resolved[name] = size
    _limits(variant, matrix, gamma, beta, token_count, width)
    return _checked(experiment, resolved)


def estimate_token_normalization(raw: Mapping[str, Any] | None = None) -> TokenNormalizationResult:
    """Validate raw or resolved inputs, then normalize every row."""
    experiment = _descriptor()
    resolved = resolve_token_normalization(experiment, {} if raw is None else raw)
    variant = resolved["variant"]
    matrix = _matrix(resolved["x"], "x")
    gamma = _vector(resolved["gamma"], "gamma")
    beta = _vector(resolved["beta"], "beta") if variant == "layer_norm" else None
    token_count, width = len(matrix), _shape(matrix, gamma, beta)
    _limits(variant, matrix, gamma, beta, token_count, width)
    calculated = _calculate(variant, matrix, gamma, beta, float(resolved["epsilon"]))
    return TokenNormalizationResult(
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(calculated),
        **calculated,
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == NORMALIZATION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged normalization descriptor is missing")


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


def _reject_variant_beta(raw: Mapping[str, Any]) -> None:
    variant = raw.get("variant")
    if variant == "rms_norm" and "beta" in raw:
        raise ContractViolation("INVALID_PARAMETER", "RMSNorm rejects beta")
    if variant == "layer_norm" and raw.get("beta") is None:
        raise ContractViolation("INVALID_PARAMETER", "LayerNorm requires beta")


def _epsilon(value: object) -> float:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "epsilon rejects explicit null")
    if type(value) is bool or type(value) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", "epsilon requires a float")
    number = float(value)
    if not math.isfinite(number):
        raise ContractViolation("INVALID_PARAMETER", "epsilon rejects nonfinite values")
    if number < _MIN_EPSILON or number > _MAX_EPSILON:
        raise ContractViolation("INVALID_PARAMETER", "epsilon must be positive and inside the supported range")
    return number


def _matrix(value: object, key: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)) or len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be a nonempty matrix")
    rows = [_vector(row, key) for row in value]
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a ragged matrix")
    return tuple(rows)


def _vector(value: object, key: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)) or len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be a nonempty vector")
    items: list[float] = []
    for item in value:
        if type(item) not in {int, float} or isinstance(item, bool):
            raise ContractViolation("INVALID_PARAMETER", f"{key} contains a non-number")
        number = float(item)
        if not math.isfinite(number) or abs(number) > _MAX_ABS_ELEMENT:
            raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the supported domain")
        items.append(number)
    return tuple(items)


def _shape(
    matrix: Sequence[Sequence[float]],
    gamma: Sequence[float],
    beta: Sequence[float] | None,
) -> int:
    width = len(matrix[0])
    if len(gamma) != width or (beta is not None and len(beta) != width):
        raise ContractViolation("INVALID_PARAMETER", "gamma and beta widths must match d")
    token_count = len(matrix)
    if token_count > _MAX_ROWS:
        raise ContractViolation("INVALID_PARAMETER", "row count exceeds the declared bound")
    if width > _MAX_WIDTH:
        raise ContractViolation("INVALID_PARAMETER", "width exceeds the declared bound")
    return width


def _limits(
    variant: str,
    matrix: Sequence[Sequence[float]],
    gamma: Sequence[float],
    beta: Sequence[float] | None,
    token_count: int,
    width: int,
) -> None:
    inputs = token_count * width + len(gamma) + (0 if beta is None else len(beta))
    statistics = 3 if variant == "layer_norm" else 2
    work = 4 * token_count * width + 2 * token_count
    elements = token_count * width + statistics * token_count
    serialized = elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES
    del matrix
    if inputs > _MAX_INPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "normalization inputs exceed the declared element bound")
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "normalization work exceeds the declared bound")
    if elements > _MAX_OUTPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "normalization output exceeds the declared bound")
    if serialized > _MAX_SERIALIZED_BYTES:
        raise ContractViolation("INVALID_PARAMETER", "serialized normalization result exceeds the declared bound")


def _calculate(
    variant: str,
    matrix: Sequence[Sequence[float]],
    gamma: Sequence[float],
    beta: Sequence[float] | None,
    epsilon: float,
) -> dict[str, Any]:
    if variant == "layer_norm":
        if beta is None:
            raise ContractViolation("INVALID_PARAMETER", "LayerNorm requires beta")
        rows = [normalization.layer_norm_row(row, gamma, beta, epsilon) for row in matrix]
        return {
            "variant": variant,
            "output": tuple(row.output for row in rows),
            "means": tuple(row.mean for row in rows),
            "variances": tuple(row.variance for row in rows),
            "denominators": tuple(row.denominator for row in rows),
            "epsilon": epsilon,
            "token_count": len(matrix),
            "model_dimension": len(gamma),
        }
    rows = [normalization.rms_norm_row(row, gamma, epsilon) for row in matrix]
    return {
        "variant": variant,
        "output": tuple(row.output for row in rows),
        "mean_squares": tuple(row.mean_square for row in rows),
        "denominators": tuple(row.denominator for row in rows),
        "epsilon": epsilon,
        "token_count": len(matrix),
        "model_dimension": len(gamma),
    }


def _outputs(calculated: Mapping[str, Any]) -> tuple[OutputValue, ...]:
    values: list[OutputValue] = [
        _indexed_table("normalized", "feature_index", "value", calculated["output"]),
        _count("token_count", calculated["token_count"]),
        _count("model_dimension", calculated["model_dimension"]),
        _finite("epsilon", calculated["epsilon"]),
    ]
    if calculated["variant"] == "layer_norm":
        values.extend((
            _statistic("layer_mean", "mean", calculated["means"]),
            _statistic("layer_variance", "variance", calculated["variances"]),
            _statistic("layer_denominator", "denominator", calculated["denominators"]),
        ))
    else:
        values.extend((
            _statistic("rms_mean_square", "mean_square", calculated["mean_squares"]),
            _statistic("rms_denominator", "denominator", calculated["denominators"]),
        ))
    return tuple(values)


def _statistic(output_id: str, value_name: str, values: Sequence[float]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=item, unit=None),
        )
        for index, item in enumerate(values)
    )
    return _table(output_id, ("row_index", value_name), ("int", "finite_float"), rows)


def _finite(output_id: str, value: float) -> OutputValue:
    return OutputValue(output_id=output_id, scalar=ScalarValue(state="finite", value=value, unit=None))


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
