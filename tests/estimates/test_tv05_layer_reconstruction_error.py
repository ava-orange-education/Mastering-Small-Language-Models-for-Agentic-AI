"""Independent checks for weight MSE and layer reconstruction error."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.layer_reconstruction_error import _descriptor as descriptor
from utm_lab.estimates.layer_reconstruction_error import (
    estimate_layer_reconstruction_error,
    resolve_layer_reconstruction_error,
)

_TOLERANCE = 1e-12


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "weights": [[1.0], [1.0]],
        "candidate_a": [[0.75], [1.0]],
        "candidate_b": [[1.0], [0.5]],
        "calibration": [[4.0, 0.0], [0.0, 1.0]],
        "held_out": [[0.0, 4.0], [1.0, 0.0]],
    }
    payload.update(overrides)
    return payload


def _forms(error: object, direct: str, trace: str) -> None:
    assert getattr(error, direct) == getattr(error, trace)
    _close(getattr(error, direct), getattr(error, trace))


def test_tv05_primary_mse_and_reconstruction_errors() -> None:
    result = estimate_layer_reconstruction_error(_request())
    _close(result.candidate_a_error.weight_mse, 1 / 32)
    _close(result.candidate_b_error.weight_mse, 1 / 8)
    _close(result.candidate_a_error.calibration_direct, 1)
    _close(result.candidate_b_error.calibration_direct, 1 / 4)
    _close(result.candidate_a_error.held_out_direct, 1 / 16)
    _close(result.candidate_b_error.held_out_direct, 4)
    for error in (result.candidate_a_error, result.candidate_b_error):
        _forms(error, "calibration_direct", "calibration_trace")
        _forms(error, "held_out_direct", "held_out_trace")
        assert error.calibration_agreement == 1
        assert error.held_out_agreement == 1
    assert result.candidate_a_error.weight_mse < result.candidate_b_error.weight_mse
    assert result.candidate_a_error.calibration_direct > result.candidate_b_error.calibration_direct
    assert result.candidate_a_error.held_out_direct < result.candidate_b_error.held_out_direct


def test_tv05_off_diagonal_zero_and_multiple_outputs() -> None:
    off = estimate_layer_reconstruction_error(
        _request(
            weights=[[1.0], [1.0]],
            candidate_a=[[0.0], [0.0]],
            candidate_b=[[0.0], [0.0]],
            calibration=[[1.0, 1.0]],
            held_out=[[1.0, 1.0]],
        )
    )
    assert off.candidate_a_error.calibration_direct == 4.0
    assert off.candidate_a_error.calibration_trace == 4.0
    same = estimate_layer_reconstruction_error(
        _request(candidate_a=[[1.0], [1.0]], candidate_b=[[1.0], [1.0]])
    )
    assert same.candidate_a_error.weight_mse == 0.0
    assert same.candidate_a_error.calibration_direct == 0.0
    assert same.candidate_a_error.held_out_direct == 0.0
    eye = [[1.0, 0.0], [0.0, 1.0]]
    multi = estimate_layer_reconstruction_error(
        _request(
            weights=eye,
            candidate_a=[[0.0, 0.0], [0.0, 0.0]],
            candidate_b=eye,
            calibration=[[1.0, 2.0]],
            held_out=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        )
    )
    assert multi.n_cal == 1 and multi.n_hold == 3 and multi.d_out == 2
    _close(multi.candidate_a_error.weight_mse, 0.5)
    assert multi.candidate_a_error.calibration_direct == 5.0
    assert multi.candidate_a_error.held_out_direct == 4.0
    assert multi.candidate_a_error.calibration_trace == 5.0
    assert multi.candidate_a_error.held_out_trace == 4.0
    assert multi.candidate_b_error.weight_mse == 0.0
    assert multi.candidate_b_error.calibration_direct == 0.0
    assert multi.candidate_b_error.held_out_direct == 0.0


def test_tv05_integer_inputs_match_floating_point_outputs() -> None:
    integers = estimate_layer_reconstruction_error(
        _request(
            weights=[[1], [1]],
            candidate_a=[[0.75], [1]],
            candidate_b=[[1], [0.5]],
            calibration=[[4, 0], [0, 1]],
            held_out=[[0, 4], [1, 0]],
        )
    )
    floats = estimate_layer_reconstruction_error(_request())
    assert integers.candidate_a_error == floats.candidate_a_error
    assert integers.candidate_b_error == floats.candidate_b_error


def test_tv05_rejects_malformed_matrices_before_products(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object) -> float:
        raise AssertionError("matrix evaluation must not run")

    monkeypatch.setattr(
        "utm_lab.estimates.layer_reconstruction_error._direct_squared",
        fail,
    )
    monkeypatch.setattr(
        "utm_lab.estimates.layer_reconstruction_error._trace_squared",
        fail,
    )
    experiment = descriptor()
    cases = [
        (_request(weights=None), "weights rejects explicit null"),
        (_request(weights=[]), "weights requires a nonempty matrix"),
        (_request(weights="1"), "weights requires a matrix"),
        (_request(weights=[[1.0], [1.0, 0.0]]), "weights rejects a ragged matrix"),
        (_request(candidate_a=[[True], [1.0]]), "candidate_a must be finite numbers"),
        (_request(candidate_b=[["1"], [1.0]]), "candidate_b must be finite numbers"),
        (_request(calibration=[[float("nan"), 0.0]]), "calibration rejects nonfinite"),
        (_request(held_out=[[float("inf"), 0.0]]), "held_out rejects nonfinite"),
        (_request(weights=[[10**400], [0]]), "weights magnitude exceeds"),
        (_request(candidate_a=[[1.0]]), "candidate_a shape does not match"),
        (_request(calibration=[[1.0]]), "calibration columns do not match"),
        (_request(held_out=[[1.0, 0.0, 0.0]]), "held_out columns do not match"),
    ]
    for payload, message in cases:
        with pytest.raises(ContractViolation, match=message):
            resolve_layer_reconstruction_error(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_layer_reconstruction_error(payload)


def test_tv05_accepts_and_rejects_reconstruction_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object) -> float:
        raise AssertionError("matrix evaluation must not run")

    monkeypatch.setattr(
        "utm_lab.estimates.layer_reconstruction_error._direct_squared",
        fail,
    )
    monkeypatch.setattr(
        "utm_lab.estimates.layer_reconstruction_error._trace_squared",
        fail,
    )
    experiment = descriptor()

    def zeros(rows: int, cols: int) -> list[list[float]]:
        return [[0.0 for _ in range(cols)] for _ in range(rows)]

    def square(d_in: int, d_out: int, n_cal: int, n_hold: int) -> dict[str, object]:
        return {
            "weights": zeros(d_in, d_out),
            "candidate_a": zeros(d_in, d_out),
            "candidate_b": zeros(d_in, d_out),
            "calibration": zeros(n_cal, d_in),
            "held_out": zeros(n_hold, d_in),
        }

    admitted = [
        square(4, 1, 1, 1),
        square(1, 4, 1, 1),
        square(1, 1, 4, 1),
        square(1, 1, 1, 4),
        {"weights": [[8.0]], "candidate_a": [[0.0]], "candidate_b": [[0.0]], "calibration": [[0.0]], "held_out": [[0.0]]},
        square(2, 4, 4, 2),
        square(4, 1, 1, 1),
        square(4, 1, 2, 1),
        square(2, 4, 4, 2),
    ]
    for payload in admitted:
        resolve_layer_reconstruction_error(experiment, payload)
    rejected = [
        (square(5, 1, 1, 1), "input dimension exceeds"),
        (square(1, 5, 1, 1), "output dimension exceeds"),
        (square(1, 1, 5, 1), "calibration rows exceed"),
        (square(1, 1, 1, 5), "held-out rows exceed"),
        (square(4, 2, 3, 2), "input elements exceed"),
        (square(4, 2, 1, 1), "serialized reconstruction exceeds"),
        (square(4, 1, 2, 2), "intermediate storage exceeds"),
        (square(2, 4, 4, 4), "reconstruction work exceeds"),
    ]
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve_layer_reconstruction_error(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_layer_reconstruction_error(payload)
