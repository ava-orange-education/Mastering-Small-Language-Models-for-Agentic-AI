"""Independent checks for tensor, channel, and group symmetric quantization."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.symmetric_granularity import _descriptor as descriptor
from utm_lab.estimates.symmetric_granularity import (
    estimate_symmetric_granularity,
    resolve_symmetric_granularity,
)

_TOLERANCE = 1e-12
_WEIGHTS = [[8.0, 1.0, 1.0], [1.0, -1.0, 0.0]]


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {"weights": _WEIGHTS, "bits": 3, "group_width": 2}
    payload.update(overrides)
    return payload


def _scales(result: object, scheme: int) -> list[float]:
    return [block.scale for block in result.blocks if block.scheme == scheme]  # type: ignore[attr-defined]


def test_tv05_fixture_scales_codes_and_mse() -> None:
    result = estimate_symmetric_granularity(_request())
    assert result.code_limit == 3
    assert _scales(result, 0) == [8 / 3]
    assert result.tensor_codes == ((3, 0, 0), (0, 0, 0))
    assert result.tensor_reconstructed == ((8.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    _close(result.tensor_mse, 2 / 3)
    for actual, expected in zip(_scales(result, 1), (8 / 3, 1 / 3), strict=True):
        _close(actual, expected)
    assert result.channel_codes == ((3, 0, 0), (3, -3, 0))
    assert result.channel_reconstructed == ((8.0, 0.0, 0.0), (1.0, -1.0, 0.0))
    _close(result.channel_mse, 1 / 3)
    for actual, expected in zip(_scales(result, 2), (8 / 3, 1 / 3, 1 / 3, 1.0), strict=True):
        _close(actual, expected)
    assert result.group_codes == ((3, 0, 3), (3, -3, 0))
    assert result.group_reconstructed == ((8.0, 0.0, 1.0), (1.0, -1.0, 0.0))
    _close(result.group_mse, 1 / 6)
    assert [sum(block.scheme == scheme for block in result.blocks) for scheme in range(3)] == [1, 2, 4]
    groups = [block for block in result.blocks if block.scheme == 2]
    assert [(block.row_start, block.row_end, block.col_start, block.col_end) for block in groups] == [
        (0, 1, 0, 2),
        (0, 1, 2, 3),
        (1, 2, 0, 2),
        (1, 2, 2, 3),
    ]


def test_tv05_zero_blocks_tails_and_wide_groups() -> None:
    zeros = estimate_symmetric_granularity(
        _request(weights=[[0.0, 0.0], [0.0, 0.0]], group_width=2)
    )
    assert all(block.scale == 1.0 for block in zeros.blocks)
    assert zeros.group_codes == ((0, 0), (0, 0))
    assert zeros.group_reconstructed == ((0.0, 0.0), (0.0, 0.0))
    assert zeros.group_mse == 0.0
    mixed = estimate_symmetric_granularity(
        _request(weights=[[8.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    )
    assert [block.scale for block in mixed.blocks if block.scheme == 1][1] == 1.0
    assert mixed.channel_codes[1] == (0, 0, 0)
    assert all(block.row_end == block.row_start + 1 for block in mixed.blocks if block.scheme == 2)
    assert all(block.col_end <= 3 for block in mixed.blocks if block.scheme == 2)
    for group_width in (3, 4):
        wide = estimate_symmetric_granularity(_request(group_width=group_width))
        assert wide.group_codes == wide.channel_codes
        assert wide.group_reconstructed == wide.channel_reconstructed
        for left, right in zip(_scales(wide, 2), _scales(wide, 1), strict=True):
            _close(left, right)
    signed = estimate_symmetric_granularity(_request(weights=[[8.0, -8.0]], group_width=2))
    assert signed.tensor_codes == ((3, -3),)
    assert signed.tensor_reconstructed == ((8.0, -8.0),)
    assert signed.tensor_mse == 0.0


def test_tv05_integer_weights_match_floating_point_outputs() -> None:
    integers = estimate_symmetric_granularity(
        _request(weights=[[8, 1, 1], [1, -1, 0]])
    )
    floats = estimate_symmetric_granularity(_request())
    assert integers.tensor_codes == floats.tensor_codes
    assert integers.channel_codes == floats.channel_codes
    assert integers.group_codes == floats.group_codes
    assert integers.tensor_reconstructed == floats.tensor_reconstructed
    assert integers.channel_reconstructed == floats.channel_reconstructed
    assert integers.group_reconstructed == floats.group_reconstructed
    assert integers.tensor_mse == floats.tensor_mse
    assert integers.channel_mse == floats.channel_mse
    assert integers.group_mse == floats.group_mse
    assert [block.scale for block in integers.blocks] == [block.scale for block in floats.blocks]
    assert [
        (block.scheme, block.row_start, block.row_end, block.col_start, block.col_end)
        for block in integers.blocks
    ] == [
        (block.scheme, block.row_start, block.row_end, block.col_start, block.col_end)
        for block in floats.blocks
    ]
    assert [sum(block.scheme == scheme for block in integers.blocks) for scheme in range(3)] == [1, 2, 4]


def test_tv05_all_zero_matrix_uses_unit_scales() -> None:
    result = estimate_symmetric_granularity(
        {"weights": [[0, 0], [0, 0]], "bits": 8, "group_width": 2}
    )
    assert result.code_limit == 127
    assert all(block.scale == 1.0 for block in result.blocks)
    assert [sum(block.scheme == scheme for block in result.blocks) for scheme in range(3)] == [1, 2, 2]
    assert [(block.row_start, block.row_end, block.col_start, block.col_end) for block in result.blocks] == [
        (0, 2, 0, 2),
        (0, 1, 0, 2),
        (1, 2, 0, 2),
        (0, 1, 0, 2),
        (1, 2, 0, 2),
    ]
    zeros = ((0, 0), (0, 0))
    assert result.tensor_codes == result.channel_codes == result.group_codes == zeros
    assert (
        result.tensor_reconstructed
        == result.channel_reconstructed
        == result.group_reconstructed
        == ((0.0, 0.0), (0.0, 0.0))
    )
    assert result.tensor_mse == result.channel_mse == result.group_mse == 0.0


def test_tv05_rejects_malformed_weights_before_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(value: float) -> int:
        raise AssertionError("rounding must not run")

    monkeypatch.setattr(
        "utm_lab.estimates.scalar_affine_quantization._round_ties_to_even",
        fail,
    )
    experiment = descriptor()
    cases = [
        (_request(weights=[]), "weights requires a nonempty matrix"),
        (_request(weights=None), "weights rejects explicit null"),
        (_request(weights="8"), "weights requires a matrix"),
        (_request(weights=[[8.0, 1.0], [1.0]]), "weights rejects a ragged matrix"),
        (_request(weights=[[True]]), "weights must be floats"),
        (_request(weights=[["8"]]), "weights must be floats"),
        (_request(weights=[[float("nan")]]), "weights rejects nonfinite"),
        (_request(weights=[[float("inf")]]), "weights rejects nonfinite"),
        (_request(bits=True), "bits requires an int"),
        (_request(bits=1), "bit width is outside"),
        (_request(bits=9), "bit width is outside"),
        (_request(group_width=True), "group_width requires an int"),
        (_request(group_width=0), "group width must be positive"),
        (_request(group_width=-1), "group width must be positive"),
    ]
    for payload, message in cases:
        with pytest.raises(ContractViolation, match=message):
            resolve_symmetric_granularity(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_symmetric_granularity(payload)


def test_tv05_accepts_and_rejects_declared_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(value: float) -> int:
        raise AssertionError("rounding must not run")

    monkeypatch.setattr(
        "utm_lab.estimates.scalar_affine_quantization._round_ties_to_even",
        fail,
    )
    experiment = descriptor()
    admitted = [
        {"weights": [[0.0]] * 4, "bits": 2, "group_width": 1},
        {"weights": [[0.0] * 4], "bits": 2, "group_width": 4},
        {"weights": [[0.0] * 4, [0.0] * 4], "bits": 2, "group_width": 4},
        {"weights": [[8.0]], "bits": 3, "group_width": 1},
        {"weights": [[0.0]], "bits": 3, "group_width": 4},
        {"weights": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], "bits": 2, "group_width": 1},
        {"weights": [[0.0] * 4, [0.0] * 4], "bits": 4, "group_width": 4},
        {"weights": [[0.0] * 4, [0.0] * 4], "bits": 4, "group_width": 2},
        {"weights": [[8.0]], "bits": 8, "group_width": 1},
        {"weights": [[0.0]], "bits": 8, "group_width": 1},
        {"weights": [[0.0, 0.0], [0.0, 0.0]], "bits": 8, "group_width": 2},
    ]
    for payload in admitted:
        resolve_symmetric_granularity(experiment, payload)
    rejected = [
        ({"weights": [[0.0]] * 5, "bits": 2, "group_width": 1}, "row count exceeds"),
        ({"weights": [[0.0] * 5], "bits": 2, "group_width": 1}, "column count exceeds"),
        ({"weights": [[0.0] * 3] * 3, "bits": 2, "group_width": 1}, "matrix elements exceed"),
        ({"weights": [[9.0]], "bits": 3, "group_width": 1}, "weight magnitude exceeds"),
        ({"weights": [[0.0]], "bits": 3, "group_width": 5}, "group width exceeds"),
        ({"weights": [[0.0, 0.0]] * 4, "bits": 2, "group_width": 1}, "scale count exceeds"),
        (
            {"weights": [[0.0] * 4, [0.0] * 4], "bits": 5, "group_width": 4},
            "quantization work exceeds",
        ),
        (
            {"weights": [[0.0] * 4, [0.0] * 4], "bits": 2, "group_width": 1},
            "serialized quantization exceeds",
        ),
        ({"weights": [[5e-324]], "bits": 3, "group_width": 1}, "scale is not finite and positive"),
        ({"weights": [[10**400]], "bits": 3, "group_width": 1}, "weight magnitude exceeds"),
        ({"weights": [[9]], "bits": 3, "group_width": 1}, "weight magnitude exceeds"),
        ({"weights": [[0.0]] * 5, "bits": 8, "group_width": 1}, "row count exceeds"),
        (
            {"weights": [[0.0] * 4, [0.0] * 4], "bits": 8, "group_width": 4},
            "quantization work exceeds",
        ),
    ]
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve_symmetric_granularity(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_symmetric_granularity(payload)
