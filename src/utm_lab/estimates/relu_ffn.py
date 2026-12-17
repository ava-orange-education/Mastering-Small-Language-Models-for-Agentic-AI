"""Row-local position-wise ReLU feed-forward primitive.

The same weights and biases apply to every token. Each bias is broadcast
across rows. This module does not know about the catalog or serialization.
"""

import math
from collections.abc import Sequence

from utm_lab.contracts.errors import ContractViolation


def position_wise_relu(
    tokens: Sequence[Sequence[float]],
    first_weight: Sequence[Sequence[float]],
    first_bias: Sequence[float],
    second_weight: Sequence[Sequence[float]],
    second_bias: Sequence[float],
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    """Return preactivations Z, ReLU activations H, and the affine projection F."""
    preactivation: list[tuple[float, ...]] = []
    activated: list[tuple[float, ...]] = []
    projected: list[tuple[float, ...]] = []
    for token in tokens:
        hidden = tuple(
            sum(token[row] * column[feature] for row, column in enumerate(first_weight)) + first_bias[feature]
            for feature in range(len(first_bias))
        )
        relu = tuple(max(0.0, value) for value in hidden)
        output = tuple(
            sum(relu[row] * column[feature] for row, column in enumerate(second_weight)) + second_bias[feature]
            for feature in range(len(second_bias))
        )
        _require_finite((*hidden, *relu, *output))
        preactivation.append(hidden)
        activated.append(relu)
        projected.append(output)
    return tuple(preactivation), tuple(activated), tuple(projected)


def _require_finite(values: Sequence[float]) -> None:
    if any(not math.isfinite(value) for value in values):
        raise ContractViolation("INVALID_PARAMETER", "feed-forward arithmetic is outside the supported domain")
