"""Weighted two-adapter LoRA composition, cancellation, and declared bounds."""

import copy
import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.weighted_lora_composition import _descriptor as descriptor
from utm_lab.estimates.weighted_lora_composition import (
    estimate_weighted_lora_composition as estimate,
)
from utm_lab.estimates.weighted_lora_composition import (
    resolve_weighted_lora_composition as resolve,
)


def _fixture(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "w0": [[1, 0, 2], [0, -1, 1]],
        "inputs": [[1, 2, -1], [0, 1, 1]],
        "factor_a1": [[1, 0, 2]],
        "factor_b1": [[2], [-1]],
        "alpha_1": 2,
        "coefficient_1": 0.5,
        "factor_a2": [[0, 1, 1], [1, -1, 0]],
        "factor_b2": [[1, 1], [2, 0]],
        "alpha_2": 3,
        "coefficient_2": -1,
    }
    payload.update(overrides)
    return payload


def _blank(
    batch: int,
    d_in: int,
    d_out: int,
    rank_1: int,
    rank_2: int,
    fill: object = 0,
    alpha: object = 1,
    coefficient: object = 1,
) -> dict[str, object]:
    return {
        "w0": [[fill] * d_in for _ in range(d_out)],
        "inputs": [[fill] * d_in for _ in range(batch)],
        "factor_a1": [[fill] * d_in for _ in range(rank_1)],
        "factor_b1": [[fill] * rank_1 for _ in range(d_out)],
        "alpha_1": alpha,
        "coefficient_1": coefficient,
        "factor_a2": [[fill] * d_in for _ in range(rank_2)],
        "factor_b2": [[fill] * rank_2 for _ in range(d_out)],
        "alpha_2": alpha,
        "coefficient_2": coefficient,
    }


def _close(left: float, right: float) -> None:
    assert math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def _rows(left: tuple[tuple[float, ...], ...], right: tuple[tuple[float, ...], ...]) -> None:
    assert len(left) == len(right)
    for first, second in zip(left, right, strict=True):
        assert len(first) == len(second)
        for item, other in zip(first, second, strict=True):
            _close(item, other)


def _zeros(matrix: tuple[tuple[float, ...], ...]) -> None:
    for row in matrix:
        for value in row:
            _close(value, 0.0)


def test_primary_fixture_composes_both_representations() -> None:
    result = estimate(_fixture())
    _close(result.scale_1, 1.0)
    _close(result.scale_2, -1.5)
    _rows(result.delta_1, ((2.0, 0.0, 4.0), (-1.0, 0.0, -2.0)))
    _rows(result.delta_2, ((-1.5, 0.0, -1.5), (0.0, -3.0, -3.0)))
    _rows(result.delta_w, ((0.5, 0.0, 2.5), (-1.0, -3.0, -5.0)))
    _rows(result.delta_concat, result.delta_w)
    _rows(result.w_merged, ((1.5, 0.0, 4.5), (-1.0, -4.0, -4.0)))
    _rows(result.y_base, ((-1.0, -3.0), (2.0, 0.0)))
    _rows(result.y_adapter_1, ((-2.0, 1.0), (4.0, -2.0)))
    _rows(result.y_adapter_2, ((0.0, -3.0), (-1.5, -6.0)))
    _rows(result.y_unmerged, ((-3.0, -5.0), (4.5, -8.0)))
    _rows(result.y_merged, result.y_unmerged)
    assert result.combined_factor_width == 3
    assert result.rank_bound == 2
    assert result.combined_factor_width > result.rank_bound
    assert result.w_merged != result.w0


def test_swap_zero_coefficient_and_cancellation() -> None:
    original = estimate(_fixture())
    swapped = estimate(
        _fixture(
            factor_a1=[[0, 1, 1], [1, -1, 0]],
            factor_b1=[[1, 1], [2, 0]],
            alpha_1=3,
            coefficient_1=-1,
            factor_a2=[[1, 0, 2]],
            factor_b2=[[2], [-1]],
            alpha_2=2,
            coefficient_2=0.5,
        )
    )
    _rows(swapped.delta_w, original.delta_w)
    _rows(swapped.delta_concat, original.delta_concat)
    _rows(swapped.y_unmerged, original.y_unmerged)
    _rows(swapped.y_merged, original.y_merged)
    _rows(swapped.y_adapter_1, original.y_adapter_2)
    _rows(swapped.y_adapter_2, original.y_adapter_1)
    _rows(swapped.delta_1, original.delta_2)
    _rows(swapped.delta_2, original.delta_1)
    removed = estimate(_fixture(coefficient_1=0))
    _zeros(removed.delta_1)
    _zeros(removed.y_adapter_1)
    _rows(removed.delta_w, original.delta_2)
    _rows(removed.y_unmerged, removed.y_merged)
    cancelled = estimate(
        {
            "w0": [[1, 0], [0, 1]],
            "inputs": [[1, 0]],
            "factor_a1": [[1, 0]],
            "factor_b1": [[1], [0]],
            "alpha_1": 2,
            "coefficient_1": 1,
            "factor_a2": [[1, 0]],
            "factor_b2": [[1], [0]],
            "alpha_2": 2,
            "coefficient_2": -1,
        }
    )
    _rows(cancelled.w_merged, cancelled.w0)
    _rows(cancelled.y_merged, cancelled.y_base)
    _rows(cancelled.y_unmerged, cancelled.y_base)
    _zeros(cancelled.delta_w)
    _zeros(cancelled.delta_concat)


def test_inputs_stay_immutable_and_numeric_forms_match() -> None:
    payload = _fixture()
    before = copy.deepcopy(payload)
    integers = estimate(payload)
    assert payload == before
    mixed = estimate(
        _fixture(
            w0=[[1.0, 0, 2], [0, -1.0, 1]],
            inputs=[[1, 2.0, -1], [0.0, 1, 1]],
            factor_a1=[[1.0, 0, 2]],
            factor_b1=[[2], [-1.0]],
            alpha_1=2.0,
            coefficient_1=0.5,
            factor_a2=[[0, 1.0, 1], [1, -1, 0.0]],
            factor_b2=[[1.0, 1], [2, 0]],
            alpha_2=3,
            coefficient_2=-1.0,
        )
    )
    _rows(integers.delta_w, mixed.delta_w)
    _rows(integers.y_merged, mixed.y_merged)
    assert integers.rank_bound == mixed.rank_bound
    assert integers.combined_factor_width == mixed.combined_factor_width


def test_invalid_requests_do_not_multiply(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> tuple[tuple[float, ...], ...]:
        raise AssertionError("multiplied")

    monkeypatch.setattr("utm_lab.estimates.weighted_lora_composition._matmul", fail)
    experiment = descriptor()
    resolved = resolve(experiment, _fixture())
    assert resolved["combined_width"] == 3
    assert resolved["element_count"] == 27
    rejected = (
        (
            {
                "w0": [[0, 0]],
                "inputs": [[0, 0]],
                "factor_a1": [[0, 0], [0, 0]],
                "factor_b1": [[0, 0]],
                "alpha_1": 1,
                "coefficient_1": 1,
                "factor_a2": [[0, 0]],
                "factor_b2": [[0]],
                "alpha_2": 1,
                "coefficient_2": 1,
            },
            "an adapter rank is infeasible",
        ),
        (_fixture(factor_b2=[[1], [2]]), "factor shapes are incompatible"),
        (_fixture(inputs=[[1, 2], [0, 1]]), "inputs width does not match the base weight"),
        (_fixture(w0=[[True, 0, 2], [0, -1, 1]]), "w0 contains a non-number"),
        (_fixture(factor_a1=[["1", 0, 2]]), "factor_a1 contains a non-number"),
        (_fixture(inputs=None), "inputs rejects explicit null"),
        (_fixture(alpha_2=math.nan), "alpha_2 rejects nonfinite values"),
        (_fixture(coefficient_1=True), "coefficient_1 requires a float"),
        (_fixture(coefficient_2=None), "coefficient_2 rejects explicit null"),
        (_fixture(w0=[]), "w0 must be a nonempty matrix"),
        (_fixture(inputs=[[1, 2, -1], [0, 1]]), "inputs rejects a ragged matrix"),
        (_fixture(factor_b1=[[10**400], [-1]]), "factor_b1 magnitude exceeds"),
        (_fixture(alpha_1=10**400), "alpha_1 exceeds the declared bound"),
        (_fixture(alpha_2=9), "alpha_2 exceeds the declared bound"),
        (_fixture(coefficient_2=-9), "coefficient_2 exceeds the declared bound"),
        (_blank(5, 1, 1, 1, 1), "batch count exceeds the declared bound"),
        (_blank(1, 5, 1, 1, 1), "input width exceeds the declared bound"),
        (_blank(1, 1, 5, 1, 1), "output width exceeds the declared bound"),
        (_blank(1, 3, 3, 3, 1), "adapter rank exceeds the declared bound"),
        (_blank(1, 2, 2, 2, 2), "combined factor width exceeds the declared bound"),
        (_blank(1, 3, 4, 1, 2), "input elements exceed the declared bound"),
        (_blank(1, 3, 3, 1, 2), "intermediate arithmetic exceeds the declared bound"),
        (_blank(2, 3, 3, 1, 1), "matrix-product work exceeds the declared bound"),
        (_blank(1, 2, 4, 1, 1), "serialized composition exceeds the declared bound"),
        (_fixture(element_count=1), "element_count does not match the supplied inputs"),
    )
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate(payload)


def test_accepted_numeric_work_and_output_boundaries() -> None:
    magnitude = estimate(_blank(1, 1, 1, 1, 1, fill=8))
    assert math.isfinite(magnitude.y_merged[0][0])
    wide_alpha = estimate(_blank(1, 1, 1, 1, 1, alpha=8, coefficient=-8))
    _close(wide_alpha.scale_1, -64.0)
    zero_coefficient = estimate(_blank(1, 1, 1, 1, 1, fill=8, coefficient=0))
    assert zero_coefficient.scale_1 == 0.0
    assert zero_coefficient.delta_w == ((0.0,),)
    elements = estimate(_blank(4, 4, 1, 1, 1))
    assert elements.combined_factor_width == 2
    assert len(elements.y_base) == 4
    width = estimate(_blank(1, 1, 4, 1, 1))
    assert len(width.y_base[0]) == 4
    serial = estimate(_blank(1, 4, 2, 1, 1))
    assert serial.rank_1 == 1 and serial.rank_2 == 1
    assert serial.y_unmerged == serial.y_merged
    assert serial.delta_w == serial.delta_concat
