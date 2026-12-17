"""Independent checks for scalar affine quantization."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.scalar_affine_quantization import _descriptor as descriptor
from utm_lab.estimates.scalar_affine_quantization import (
    estimate_scalar_affine_quantization,
    resolve_scalar_affine_quantization,
)

_TOLERANCE = 1e-12
_VALUES = [-2.0, -1.0, -0.75, 0.0, 0.70, 2.60, 4.0]


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "values": _VALUES,
        "scale": 0.5,
        "qmin": 0,
        "qmax": 7,
        "zero_point": 2,
    }
    payload.update(overrides)
    return payload


def test_tv05_primary_fixture_codes_errors_and_flags() -> None:
    result = estimate_scalar_affine_quantization(_request())
    assert result.x_min == -1.0
    assert result.x_max == 2.5
    assert result.raw_codes == (-2, 0, 0, 2, 3, 7, 10)
    assert result.codes == (0, 0, 0, 2, 3, 7, 7)
    for actual, expected in zip(
        result.reconstructed,
        (-1.0, -1.0, -1.0, 0.0, 0.5, 2.5, 2.5),
        strict=True,
    ):
        _close(actual, expected)
    for actual, expected in zip(
        result.errors,
        (1.0, 0.0, -0.25, 0.0, -0.2, -0.1, -1.5),
        strict=True,
    ):
        _close(actual, expected)
    _close(result.mse, 269 / 560)
    assert result.outside == (1, 0, 0, 0, 0, 1, 1)
    assert result.clipped == (1, 0, 0, 0, 0, 0, 1)
    assert result.endpoint == (1, 1, 1, 0, 0, 1, 1)
    assert sum(result.outside) == 3
    assert sum(result.clipped) == 2
    assert sum(result.endpoint) == 5
    assert result.outside[5] == 1 and result.clipped[5] == 0 and result.codes[5] == 7


def test_tv05_rounding_order_zero_endpoints_and_half_scale() -> None:
    odd = estimate_scalar_affine_quantization(
        _request(values=[-0.25, 0.25], zero_point=1)
    )
    assert odd.raw_codes == (1, 1)
    assert odd.codes == (1, 1)
    assert odd.reconstructed == (0.0, 0.0)
    zero = estimate_scalar_affine_quantization(_request(values=[0.0]))
    assert zero.codes == (2,)
    assert zero.reconstructed == (0.0,)
    assert zero.clipped == (0,)
    ends = estimate_scalar_affine_quantization(_request(values=[-1.0, 2.5]))
    assert ends.codes == (0, 7)
    assert ends.clipped == (0, 0)
    assert ends.endpoint == (1, 1)
    interior = estimate_scalar_affine_quantization(_request())
    for value, error, outside in zip(
        interior.values,
        interior.errors,
        interior.outside,
        strict=True,
    ):
        if outside == 0:
            assert abs(error) <= 0.25 + _TOLERANCE


def test_tv05_rejects_malformed_values_before_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(value: float) -> int:
        raise AssertionError("rounding must not run")

    monkeypatch.setattr("utm_lab.estimates.scalar_affine_quantization._round_ties_to_even", fail)
    experiment = descriptor()
    cases = [
        (_request(values=[]), "values requires a nonempty list"),
        (_request(values=None), "values rejects explicit null"),
        (_request(values="0"), "values requires a list"),
        (_request(values=[0]), "values must be floats"),
        (_request(values=[True]), "values must be floats"),
        (_request(values=[float("nan")]), "values rejects nonfinite"),
        (_request(values=[float("inf")]), "values rejects nonfinite"),
        (_request(scale=True), "scale requires a float"),
        (_request(scale=1), "scale requires a float"),
        (_request(scale=0.0), "scale must be positive"),
        (_request(scale=-0.5), "scale must be positive"),
        (_request(scale=float("nan")), "scale rejects nonfinite"),
        (_request(qmin=True), "qmin requires an int"),
        (_request(qmax=7.0), "qmax requires an int"),
        (_request(zero_point=2.0), "zero_point requires an int"),
        (_request(qmin=7, qmax=0), "qmin must be less than qmax"),
        (_request(qmin=1, qmax=1), "qmin must be less than qmax"),
        (_request(zero_point=-1), "zero_point is outside the code range"),
        (_request(zero_point=8), "zero_point is outside the code range"),
    ]
    for payload, message in cases:
        with pytest.raises(ContractViolation, match=message):
            resolve_scalar_affine_quantization(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_scalar_affine_quantization(payload)


def test_tv05_accepts_and_rejects_declared_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(value: float) -> int:
        raise AssertionError("rounding must not run")

    monkeypatch.setattr("utm_lab.estimates.scalar_affine_quantization._round_ties_to_even", fail)
    experiment = descriptor()
    base = {"values": [0.0], "scale": 1.0, "qmin": 0, "qmax": 1, "zero_point": 0}
    admitted = [
        {**base, "values": [8.0]},
        {**base, "qmax": 16},
        {**base, "scale": 4.0},
        {**base, "values": [8.0], "scale": 0.5},
        {"values": [7.75], "scale": 0.5, "qmin": 0, "qmax": 16, "zero_point": 16},
        {**base, "scale": 4.0, "qmax": 4},
        {**base, "values": [0.0] * 8, "scale": 0.5, "qmax": 7},
    ]
    for payload in admitted:
        resolve_scalar_affine_quantization(experiment, payload)
    rejected = [
        ({**base, "values": [0.0] * 9}, "vector length exceeds"),
        ({**base, "values": [9.0]}, "input magnitude exceeds"),
        ({**base, "qmax": 17}, "code magnitude exceeds"),
        ({**base, "scale": 5.0}, "scale exceeds"),
        ({**base, "values": [8.0], "scale": 0.4}, "normalized value exceeds"),
        (
            {"values": [8.0], "scale": 0.5, "qmin": 0, "qmax": 16, "zero_point": 16},
            "raw-code bound exceeds",
        ),
        ({**base, "scale": 4.0, "qmax": 5}, "reconstruction exceeds"),
        ({**base, "scale": 4.0, "qmax": 4, "values": [0.5]}, "squared-error bound exceeds"),
        ({**base, "values": [0.0] * 8, "scale": 0.5, "qmax": 8}, "quantization work exceeds"),
        ({**base, "values": [0.0] * 8, "scale": 1.0, "qmax": 7}, "serialized quantization exceeds"),
    ]
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve_scalar_affine_quantization(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_scalar_affine_quantization(payload)
