"""LoRA forward and merge equivalence, identities, and declared bounds."""

import copy
import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.lora_forward_merge import _descriptor as descriptor
from utm_lab.estimates.lora_forward_merge import (
    estimate_lora_forward_merge as estimate,
)
from utm_lab.estimates.lora_forward_merge import (
    resolve_lora_forward_merge as resolve,
)


def _fixture(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "w0": [[1, 0, 2], [0, -1, 1]],
        "factor_a": [[1, 2, 0], [0, 1, -1]],
        "factor_b": [[2, 0], [-1, 1]],
        "inputs": [[1, 2, -1], [0, 1, 1]],
        "alpha": 3,
    }
    payload.update(overrides)
    return payload


def _blank(
    batch: int,
    d_in: int,
    d_out: int,
    rank: int,
    fill: object = 0,
    alpha: object = 1,
) -> dict[str, object]:
    return {
        "w0": [[fill] * d_in for _ in range(d_out)],
        "factor_a": [[fill] * d_in for _ in range(rank)],
        "factor_b": [[fill] * rank for _ in range(d_out)],
        "inputs": [[fill] * d_in for _ in range(batch)],
        "alpha": alpha,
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


def test_primary_fixture_matches_both_paths_and_counts() -> None:
    result = estimate(_fixture())
    assert result.rank == 2
    _close(result.scale, 1.5)
    _rows(result.delta_w, ((3.0, 6.0, 0.0), (-1.5, -1.5, -1.5)))
    _rows(result.w_merged, ((4.0, 6.0, 2.0), (-1.5, -2.5, -0.5)))
    _rows(result.y_base, ((-1.0, -3.0), (2.0, 0.0)))
    _rows(result.y_adapter, ((15.0, -3.0), (6.0, -3.0)))
    _rows(result.y_unmerged, ((14.0, -6.0), (8.0, -3.0)))
    _rows(result.y_merged, result.y_unmerged)
    assert result.dense_count == 6
    assert result.adapter_count == 10
    assert result.adapter_count > result.dense_count
    assert result.w_merged != result.w0


def test_zero_factors_zero_alpha_and_rank_one_agree() -> None:
    zeros_a = [[0, 0, 0], [0, 0, 0]]
    zeros_b = [[0, 0], [0, 0]]
    for payload in (
        _fixture(factor_a=zeros_a),
        _fixture(factor_b=zeros_b),
        _fixture(alpha=0),
    ):
        result = estimate(payload)
        _zeros(result.delta_w)
        _zeros(result.y_adapter)
        _rows(result.w_merged, result.w0)
        _rows(result.y_unmerged, result.y_base)
        _rows(result.y_merged, result.y_base)
    rank_one = estimate(
        {
            "w0": [[1, 0], [0, 1]],
            "factor_a": [[1, 2]],
            "factor_b": [[3], [-1]],
            "inputs": [[2, 1]],
            "alpha": 2,
        }
    )
    assert rank_one.rank == 1
    _close(rank_one.scale, 2.0)
    _rows(rank_one.delta_w, ((6.0, 12.0), (-2.0, -4.0)))
    _rows(rank_one.y_base, ((2.0, 1.0),))
    _rows(rank_one.y_adapter, ((24.0, -8.0),))
    _rows(rank_one.y_unmerged, ((26.0, -7.0),))
    _rows(rank_one.y_merged, rank_one.y_unmerged)
    assert rank_one.dense_count == 4
    assert rank_one.adapter_count == 4


def test_inputs_stay_immutable_and_numeric_forms_match() -> None:
    payload = _fixture()
    before = copy.deepcopy(payload)
    integers = estimate(payload)
    assert payload == before
    floats = estimate(
        _fixture(
            w0=[[1.0, 0.0, 2.0], [0.0, -1.0, 1.0]],
            factor_a=[[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]],
            factor_b=[[2.0, 0.0], [-1.0, 1.0]],
            inputs=[[1.0, 2.0, -1.0], [0.0, 1.0, 1.0]],
            alpha=3.0,
        )
    )
    mixed = estimate(
        _fixture(
            w0=[[1, 0.0, 2], [0, -1, 1.0]],
            factor_a=[[1.0, 2, 0], [0, 1.0, -1]],
            factor_b=[[2, 0.0], [-1.0, 1]],
            inputs=[[1.0, 2, -1], [0, 1.0, 1]],
            alpha=3,
        )
    )
    assert integers.delta_w == floats.delta_w == mixed.delta_w
    assert integers.w_merged == floats.w_merged == mixed.w_merged
    assert integers.y_unmerged == floats.y_unmerged == mixed.y_unmerged
    assert integers.y_merged == floats.y_merged == mixed.y_merged
    assert integers.dense_count == floats.dense_count == mixed.dense_count
    assert integers.adapter_count == floats.adapter_count == mixed.adapter_count


def test_invalid_requests_do_not_multiply(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> tuple[tuple[float, ...], ...]:
        raise AssertionError("multiplied")

    monkeypatch.setattr("utm_lab.estimates.lora_forward_merge._matmul", fail)
    experiment = descriptor()
    resolved = resolve(experiment, _fixture())
    assert resolved["rank"] == 2
    assert resolved["element_count"] == 22
    rejected = (
        (
            {
                "w0": [[0, 0]],
                "factor_a": [[0, 0], [0, 0]],
                "factor_b": [[0, 0]],
                "inputs": [[0, 0]],
                "alpha": 1,
            },
            "adapter rank is infeasible",
        ),
        (_fixture(factor_b=[[2, 0, 1], [-1, 1, 0]]), "factor shapes are incompatible"),
        (_fixture(inputs=[[1, 2], [0, 1]]), "inputs width does not match the base weight"),
        (_fixture(w0=[[True, 0, 2], [0, -1, 1]]), "w0 contains a non-number"),
        (_fixture(factor_a=[["1", 2, 0], [0, 1, -1]]), "factor_a contains a non-number"),
        (_fixture(inputs=None), "inputs rejects explicit null"),
        (_fixture(w0=[[1, math.nan, 2], [0, -1, 1]]), "w0 rejects nonfinite values"),
        (_fixture(alpha=math.inf), "alpha rejects nonfinite values"),
        (_fixture(alpha=True), "alpha requires a float"),
        (_fixture(alpha=None), "alpha rejects explicit null"),
        (_fixture(w0=[]), "w0 must be a nonempty matrix"),
        (_fixture(inputs=[[1, 2, -1], [0, 1]]), "inputs rejects a ragged matrix"),
        (_fixture(factor_b=[[10**400, 0], [-1, 1]]), "factor_b magnitude exceeds"),
        (_fixture(alpha=10**400), "alpha exceeds the declared bound"),
        (_fixture(alpha=9), "alpha exceeds the declared bound"),
        (_blank(5, 1, 1, 1), "batch count exceeds the declared bound"),
        (_blank(1, 5, 1, 1), "input width exceeds the declared bound"),
        (_blank(1, 1, 5, 1), "output width exceeds the declared bound"),
        (_blank(1, 3, 3, 3), "adapter rank exceeds the declared bound"),
        (_blank(2, 4, 2, 2), "input elements exceed the declared bound"),
        (_blank(4, 2, 3, 2), "intermediate arithmetic exceeds the declared bound"),
        (_blank(2, 2, 4, 2), "matrix-product work exceeds the declared bound"),
        (_blank(1, 2, 4, 1), "serialized LoRA exceeds the declared bound"),
        (_fixture(element_count=1), "element_count does not match the supplied inputs"),
    )
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate(payload)


def test_accepted_numeric_work_and_output_boundaries() -> None:
    magnitude = estimate(_blank(1, 1, 1, 1, fill=8))
    assert magnitude.dense_count == 1
    assert math.isfinite(magnitude.y_merged[0][0])
    wide_alpha = estimate(_blank(1, 1, 1, 1, alpha=8))
    assert wide_alpha.scale == 8.0
    zero_alpha = estimate(_blank(1, 1, 1, 1, fill=8, alpha=0))
    assert zero_alpha.scale == 0.0
    assert zero_alpha.delta_w == ((0.0,),)
    elements = estimate(_blank(1, 4, 2, 2))
    assert elements.dense_count == 8 and elements.adapter_count == 12
    intermediate = estimate(_blank(1, 4, 2, 2, alpha=0))
    assert intermediate.y_merged == intermediate.y_base
    batch = estimate(_blank(4, 1, 1, 1))
    assert len(batch.y_base) == 4
    width = estimate(_blank(1, 1, 4, 1))
    assert width.dense_count == 4 and len(width.y_base[0]) == 4
    serial = estimate(_blank(2, 3, 2, 1))
    assert serial.rank == 1 and serial.dense_count == 6
    assert serial.y_unmerged == serial.y_merged
