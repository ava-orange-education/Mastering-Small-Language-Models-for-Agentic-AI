"""Exact rational image and kernel of a row-vector map."""

from fractions import Fraction

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import IMAGE_EXPERIMENT_ID
from utm_lab.estimates.linear_map_image_and_kernel import (
    estimate_image_kernel,
    resolve_image_kernel,
)

_REFERENCE = "3|2|2|1|0|1|0|2/1,-1/1;0/1,3/1|-2/1,-1/1,1/1"
_FRACTION = "2|1|1|1|0|1|0|2/1|-1/2,1/1"


def _dot_is_zero(result) -> bool:
    for vector in result.kernel_basis:
        for column in range(result.output_dimension):
            total = sum(
                Fraction(numerator, denominator) * result.weights[row][column]
                for row, (numerator, denominator) in enumerate(vector)
            )
            if total != 0:
                return False
    return True


def test_reference_matrix_keeps_rank_nullity_and_both_bases() -> None:
    weights = [[2, -1], [0, 3], [4, 1]]
    result = estimate_image_kernel({"weights": weights})
    assert weights == [[2, -1], [0, 3], [4, 1]]
    assert result.input_dimension == 3 and result.output_dimension == 2
    assert result.rank == 2 and result.nullity == 1
    assert result.rank + result.nullity == result.input_dimension
    assert result.image_basis == (((2, 1), (-1, 1)), ((0, 1), (3, 1)))
    assert result.kernel_basis == (((-2, 1), (-1, 1), (1, 1)),)
    assert (result.injective, result.surjective, result.bijective) == (0, 1, 0)
    assert result.evidence == _REFERENCE
    assert _dot_is_zero(result)


def test_fractional_kernel_zero_matrix_and_square_maps() -> None:
    fraction = estimate_image_kernel({"weights": [[2], [1]]})
    assert fraction.kernel_basis == (((-1, 2), (1, 1)),)
    assert fraction.evidence == _FRACTION
    assert fraction.surjective == 1 and fraction.injective == 0
    assert _dot_is_zero(fraction)
    zero = estimate_image_kernel({"weights": [[0, 0], [0, 0]]})
    assert zero.rank == 0 and zero.nullity == 2
    assert zero.image_basis == ()
    assert zero.kernel_basis == (((1, 1), (0, 1)), ((0, 1), (1, 1)))
    assert "empty" in zero.evidence and _dot_is_zero(zero)
    singular = estimate_image_kernel({"weights": [[1, 2], [2, 4]]})
    assert singular.rank == 1 and singular.nullity == 1
    assert singular.image_basis == (((1, 1), (2, 1)),)
    assert singular.kernel_basis == (((-2, 1), (1, 1)),)
    assert (singular.injective, singular.surjective, singular.bijective) == (0, 0, 0)
    invertible = estimate_image_kernel({"weights": [[1, 2], [3, 4]]})
    assert invertible.rank == 2 and invertible.nullity == 0 and invertible.kernel_basis == ()
    assert invertible.bijective == 1 and invertible.image_basis[0] == ((1, 1), (2, 1))


def test_swap_proper_image_cancellation_and_bounds() -> None:
    swapped = estimate_image_kernel({"weights": [[0, 1], [1, 0]]})
    assert swapped.rank == 2 and swapped.bijective == 1
    assert swapped.pivot_columns == (0, 1)
    assert swapped.image_basis == (((0, 1), (1, 1)), ((1, 1), (0, 1)))
    proper = estimate_image_kernel({"weights": [[1, 0, 0], [0, 1, 0]]})
    assert proper.injective == 1 and proper.surjective == 0 and proper.kernel_basis == ()
    assert proper.image_basis == (
        ((1, 1), (0, 1), (0, 1)),
        ((0, 1), (1, 1), (0, 1)),
    )
    cancelled = estimate_image_kernel({"weights": [[1, 1], [2, 2]]})
    assert cancelled.rank == 1 and cancelled.kernel_basis == (((-2, 1), (1, 1)),)
    assert _dot_is_zero(cancelled)
    ends = estimate_image_kernel({"weights": [[-100], [100]]})
    assert ends.kernel_basis == (((1, 1), (1, 1)),) and _dot_is_zero(ends)
    assert estimate_image_kernel({"weights": [[-100]]}).bijective == 1
    assert estimate_image_kernel({"weights": [[100]]}).bijective == 1
    filled = [[100, 100, 100, 100] for _ in range(4)]
    maximum = estimate_image_kernel({"weights": filled})
    assert maximum.input_dimension == 4 and maximum.output_dimension == 4
    assert maximum.rank == 1 and maximum.nullity == 3 and _dot_is_zero(maximum)
    ordered = estimate_image_kernel({"weights": [[0], [1], [0]]})
    assert ordered.pivot_columns == (1,)
    assert ordered.free_columns == (0, 2)
    assert ordered.kernel_basis == (((1, 1), (0, 1), (0, 1)), ((0, 1), (0, 1), (1, 1)))
    assert ordered.image_basis == (((1, 1),),)


def test_reentry_accepts_the_derived_shape() -> None:
    experiment = next(
        item for item in load_catalog().discover() if item.experiment_id == IMAGE_EXPERIMENT_ID
    )
    weights = [[2, -1], [0, 3], [4, 1]]
    resolved = resolve_image_kernel(experiment, {"weights": weights})
    assert resolve_image_kernel(experiment, resolved) == resolved


def test_preflight_rejects_invalid_weights_before_elimination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.linear_map_image_and_kernel.evaluate_image_kernel",
        rejected,
    )
    payloads = [
        {},
        {"weights": [[1]], "note": "extra"},
        {"weights": [[True]]},
        {"weights": [[1.0]]},
        {"weights": [["1"]]},
        {"weights": [[101]]},
        {"weights": [[-101]]},
        {"weights": [[1, 2], [3]]},
        {"weights": []},
        {"weights": [[]]},
        {"weights": [[1, 2, 3, 4, 5]]},
        {"weights": [[1]] * 5},
        {"weights": None},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_image_kernel(payload)
    assert calls == []
