"""Reusable LayerNorm and RMSNorm rows.

Variance uses the population divisor, the row width. Epsilon stays inside the
square root. These functions do not know about the catalog or serialization.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

from utm_lab.contracts.errors import ContractViolation


class LayerNormRow(NamedTuple):
    mean: float
    variance: float
    denominator: float
    output: tuple[float, ...]


class RmsNormRow(NamedTuple):
    mean_square: float
    denominator: float
    output: tuple[float, ...]


def layer_norm_row(
    row: Sequence[float],
    gamma: Sequence[float],
    beta: Sequence[float],
    epsilon: float,
) -> LayerNormRow:
    """Normalize one row with population variance and an affine shift."""
    values = _aligned(row, gamma, beta)
    width = len(values)
    mean = sum(values) / width
    variance = sum((value - mean) ** 2 for value in values) / width
    denominator = _denominator(variance, epsilon)
    output = tuple(
        gamma[index] * ((value - mean) / denominator) + beta[index]
        for index, value in enumerate(values)
    )
    _require_finite((mean, variance, denominator, *output))
    return LayerNormRow(mean, variance, denominator, output)


def rms_norm_row(row: Sequence[float], gamma: Sequence[float], epsilon: float) -> RmsNormRow:
    """Normalize one row by its root mean square. There is no beta."""
    values = _aligned(row, gamma)
    width = len(values)
    mean_square = sum(value * value for value in values) / width
    denominator = _denominator(mean_square, epsilon)
    output = tuple(gamma[index] * (value / denominator) for index, value in enumerate(values))
    _require_finite((mean_square, denominator, *output))
    return RmsNormRow(mean_square, denominator, output)


def _aligned(row: Sequence[float], gamma: Sequence[float], beta: Sequence[float] | None = None) -> tuple[float, ...]:
    values = tuple(float(value) for value in row)
    if not values or len(gamma) != len(values) or (beta is not None and len(beta) != len(values)):
        raise ContractViolation("INVALID_PARAMETER", "normalization vectors must match the row width")
    return values


def _denominator(second_moment: float, epsilon: float) -> float:
    denominator = math.sqrt(second_moment + epsilon)
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ContractViolation("INVALID_PARAMETER", "normalization arithmetic is outside the supported domain")
    return denominator


def _require_finite(values: Sequence[float]) -> None:
    if any(not math.isfinite(value) for value in values):
        raise ContractViolation("INVALID_PARAMETER", "normalization arithmetic is outside the supported domain")
