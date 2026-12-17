"""Basis images and probe dots reconstruct the same exact output."""

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import LINEAR_EXPERIMENT_ID
from utm_lab.estimates.linear_map_basis_and_probes import (
    estimate_linear_map,
    resolve_linear_map,
)

_WEIGHTS = [[2, -1], [0, 3], [4, 1]]
_INPUTS = [[1, 2, 3], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
_OUTPUT = ((14, 8), (0, 3), (2, -1), (4, 1))
_EVIDENCE = (
    "4x3|3x2|4x2|2,-1;0,3;4,1|2,0,4;-1,3,1|"
    "14,8;0,3;2,-1;4,1|14,8;0,3;2,-1;4,1|1"
)


def test_ab_e02_keeps_both_reconstructions() -> None:
    inputs = [list(row) for row in _INPUTS]
    weights = [list(row) for row in _WEIGHTS]
    result = estimate_linear_map({"inputs": inputs, "weights": weights})
    assert inputs == _INPUTS and weights == _WEIGHTS
    assert result.basis_images == ((2, -1), (0, 3), (4, 1))
    assert result.probes == ((2, 0, 4), (-1, 3, 1))
    assert result.basis_output == _OUTPUT and result.probe_output == _OUTPUT
    assert result.agreement == 1
    assert result.input_rows == 4 and result.input_cols == 3
    assert result.output_rows == 4 and result.output_cols == 2
    assert result.evidence == _EVIDENCE


def test_zero_rows_cancellation_and_an_asymmetric_square() -> None:
    zero = estimate_linear_map({"inputs": [[0, 0, 0], [0, 1, 0]], "weights": _WEIGHTS})
    assert zero.basis_output == ((0, 0), (0, 3))
    assert zero.probe_output == zero.basis_output and zero.agreement == 1
    cancelled = estimate_linear_map({"inputs": [[-2, -1, 1]], "weights": _WEIGHTS})
    assert cancelled.basis_output == ((0, 0),) and cancelled.probe_output == ((0, 0),)
    square = [[1, 2], [3, 4]]
    mapped = estimate_linear_map({"inputs": [[1, 0], [0, 1]], "weights": square})
    assert mapped.basis_images == ((1, 2), (3, 4))
    assert mapped.probes == ((1, 3), (2, 4))
    assert mapped.basis_output == ((1, 2), (3, 4))
    assert mapped.probe_output == ((1, 2), (3, 4))
    assert mapped.basis_output != mapped.probes


def test_maximum_shapes_endpoints_and_reentry() -> None:
    filled = [[100, 100, 100, 100] for _ in range(4)]
    maximum = estimate_linear_map({"inputs": filled, "weights": filled})
    assert maximum.output_rows == 4 and maximum.output_cols == 4
    assert maximum.basis_output[0][0] == 40000
    assert maximum.probe_output[0][0] == 40000 and maximum.agreement == 1
    ends = estimate_linear_map(
        {"inputs": [[-100, 100]], "weights": [[-100, 100], [100, -100]]}
    )
    assert ends.basis_output == ((20000, -20000),)
    assert ends.probe_output == ((20000, -20000),)
    experiment = next(
        item
        for item in load_catalog().discover()
        if item.experiment_id == LINEAR_EXPERIMENT_ID
    )
    resolved = resolve_linear_map(experiment, {"inputs": _INPUTS, "weights": _WEIGHTS})
    assert resolve_linear_map(experiment, resolved) == resolved


def test_preflight_rejects_invalid_maps_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def rejected(resolved: object) -> object:
        calls.append(resolved)
        raise AssertionError("evaluate called")

    monkeypatch.setattr(
        "utm_lab.estimates.linear_map_basis_and_probes.evaluate_linear_map",
        rejected,
    )
    payloads = [
        {},
        {"inputs": [[1]], "note": "extra"},
        {"inputs": [[True]], "weights": [[1]]},
        {"inputs": [[1.0]], "weights": [[1]]},
        {"inputs": [["1"]], "weights": [[1]]},
        {"inputs": [[101]], "weights": [[1]]},
        {"inputs": [[-101]], "weights": [[1]]},
        {"inputs": [[1, 2], [3]], "weights": [[1], [1]]},
        {"inputs": [], "weights": [[1]]},
        {"inputs": [[]], "weights": [[1]]},
        {"inputs": [[1, 2, 3, 4, 5]], "weights": [[1], [1], [1], [1], [1]]},
        {"inputs": [[1]] * 5, "weights": [[1]]},
        {"inputs": [[1, 2]], "weights": [[1]]},
        {"inputs": None, "weights": [[1]]},
        {"weights": [[1]]},
    ]
    for payload in payloads:
        with pytest.raises(ContractViolation):
            estimate_linear_map(payload)
    assert calls == []
