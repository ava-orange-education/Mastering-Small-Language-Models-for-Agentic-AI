"""Weight MSE compared with layer-local reconstruction error.

The row-vector convention is Y = X @ W. For a candidate Wq, D = W - Wq.
Weight MSE averages D**2 over weight elements. Reconstruction error is the
squared Frobenius norm of X @ D. The derived identity

    ||X @ D||_F**2 = trace(D.T @ (X.T @ X) @ D)

keeps every off-diagonal Gram term. Calibration and held-out activations are
evaluated separately. Arithmetic is IEEE-754 binary64.

C05-M04, pp. 122-124, and Figure 5.4 are the public references.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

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
from utm_lab.contracts.units import LAYER_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count

_MAX_DIN = 4
_MAX_DOUT = 4
_MAX_CAL = 4
_MAX_HOLD = 4
_MAX_MAGNITUDE = 8.0
_MAX_ELEMENTS = 40
_MAX_STORAGE = 56
_MAX_SERIAL = 44
_MAX_WORK = 200
_TOLERANCE = 1e-12
_LABEL = "analytical layer reconstruction error comparison"
_DERIVED_KEYS = ("d_in", "d_out", "n_cal", "n_hold", "element_count")
_MATRIX_KEYS = ("weights", "candidate_a", "candidate_b", "calibration", "held_out")
_RECORDED_ASSUMPTIONS = (
    "The trace identity is derived. Figure 5.4 is the layer-local reconstruction reference.",
    "Y = X @ W. D = W - Wq. Weight MSE averages D**2 over d_in * d_out.",
    "Reconstruction error is the squared Frobenius sum ||X @ D||_F**2, not an average.",
    "trace(D.T @ (X.T @ X) @ D) includes the off-diagonal Gram terms.",
    "Calibration and held-out activations are evaluated separately.",
    "Agreement is 1 when direct and trace forms match within 1e-12, else 0.",
    "Outputs are analytical estimates for the supplied matrices. Arithmetic is binary64.",
    (
        "Bounds: 4 by 4 weights, 4 calibration rows, 4 held-out rows; magnitude 8; "
        "40 input elements; storage is those elements plus two Gram matrices, at most 56; "
        "serialized Gram and weight cells at most 44; work is rows * d_in * (d_in + 2*d_out) "
        "plus 4 * d_in * d_in * d_out, at most 200."
    ),
)


class CandidateError(BaseModel):
    """Weight MSE and both forms of reconstruction error for one candidate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weight_mse: float
    calibration_direct: float
    calibration_trace: float
    calibration_agreement: StrictInt
    held_out_direct: float
    held_out_trace: float
    held_out_agreement: StrictInt


class LayerReconstructionResult(BaseModel):
    """Independent candidate comparisons on two activation sets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weights: tuple[tuple[float, ...], ...]
    candidate_a: tuple[tuple[float, ...], ...]
    candidate_b: tuple[tuple[float, ...], ...]
    calibration: tuple[tuple[float, ...], ...]
    held_out: tuple[tuple[float, ...], ...]
    d_in: StrictInt
    d_out: StrictInt
    n_cal: StrictInt
    n_hold: StrictInt
    candidate_a_error: CandidateError
    candidate_b_error: CandidateError
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_layer_reconstruction_error(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate shapes and resource bounds before any matrix product."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    matrices = {key: _matrix(key, supplied) for key in _MATRIX_KEYS}
    weights = matrices["weights"]
    d_in = len(weights)
    d_out = len(weights[0])
    _compatible(weights, matrices["candidate_a"], "candidate_a")
    _compatible(weights, matrices["candidate_b"], "candidate_b")
    calibration = matrices["calibration"]
    held_out = matrices["held_out"]
    if len(calibration[0]) != d_in:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "calibration columns do not match the weight matrix",
        )
    if len(held_out[0]) != d_in:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "held_out columns do not match the weight matrix",
        )
    n_cal = len(calibration)
    n_hold = len(held_out)
    _bounds(d_in, d_out, n_cal, n_hold)
    if claimed["d_in"] is not None and claimed["d_in"] != d_in:
        raise ContractViolation("INVALID_PARAMETER", "d_in does not match the supplied weights")
    if claimed["d_out"] is not None and claimed["d_out"] != d_out:
        raise ContractViolation("INVALID_PARAMETER", "d_out does not match the supplied weights")
    if claimed["n_cal"] is not None and claimed["n_cal"] != n_cal:
        raise ContractViolation("INVALID_PARAMETER", "n_cal does not match the calibration rows")
    if claimed["n_hold"] is not None and claimed["n_hold"] != n_hold:
        raise ContractViolation("INVALID_PARAMETER", "n_hold does not match the held-out rows")
    elements = _elements(d_in, d_out, n_cal, n_hold)
    if claimed["element_count"] is not None and claimed["element_count"] != elements:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "element_count does not match the supplied matrices",
        )
    return _checked(experiment, {**matrices, **_derived(d_in, d_out, n_cal, n_hold, elements)})


def estimate_layer_reconstruction_error(
    raw: Mapping[str, Any] | None = None,
) -> LayerReconstructionResult:
    """Validate the matrices, then compare both candidates."""
    experiment = _descriptor()
    resolved = resolve_layer_reconstruction_error(experiment, {} if raw is None else raw)
    return _compare(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == LAYER_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged layer-reconstruction descriptor is missing")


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


def _matrix(key: str, supplied: Mapping[str, Any]) -> tuple[tuple[float, ...], ...]:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a matrix")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a nonempty matrix")
    width: int | None = None
    rows: list[tuple[float, ...]] = []
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires a matrix")
        if len(row) == 0:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires a nonempty matrix")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a ragged matrix")
        rows.append(tuple(_finite_entry(key, item) for item in row))
    return tuple(rows)


def _finite_entry(key: str, item: object) -> float:
    if type(item) is bool or type(item) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be finite numbers")
    if type(item) is int:
        if abs(item) > _MAX_MAGNITUDE:
            raise ContractViolation("INVALID_PARAMETER", f"{key} magnitude exceeds the declared bound")
        number = float(item)
    else:
        if not math.isfinite(item):
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects nonfinite values")
        if abs(item) > _MAX_MAGNITUDE:
            raise ContractViolation("INVALID_PARAMETER", f"{key} magnitude exceeds the declared bound")
        number = item
    return 0.0 if number == 0.0 else number


def _compatible(
    weights: Sequence[Sequence[float]],
    candidate: Sequence[Sequence[float]],
    key: str,
) -> None:
    if len(candidate) != len(weights) or len(candidate[0]) != len(weights[0]):
        raise ContractViolation("INVALID_PARAMETER", f"{key} shape does not match the weight matrix")


def _bounds(d_in: int, d_out: int, n_cal: int, n_hold: int) -> None:
    if d_in > _MAX_DIN:
        raise ContractViolation("INVALID_PARAMETER", "input dimension exceeds the declared bound")
    if d_out > _MAX_DOUT:
        raise ContractViolation("INVALID_PARAMETER", "output dimension exceeds the declared bound")
    if n_cal > _MAX_CAL:
        raise ContractViolation("INVALID_PARAMETER", "calibration rows exceed the declared bound")
    if n_hold > _MAX_HOLD:
        raise ContractViolation("INVALID_PARAMETER", "held-out rows exceed the declared bound")
    if _elements(d_in, d_out, n_cal, n_hold) > _MAX_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "input elements exceed the declared bound")
    if _serial(d_in, d_out) > _MAX_SERIAL:
        raise ContractViolation("INVALID_PARAMETER", "serialized reconstruction exceeds the declared bound")
    if _storage(d_in, d_out, n_cal, n_hold) > _MAX_STORAGE:
        raise ContractViolation("INVALID_PARAMETER", "intermediate storage exceeds the declared bound")
    if _work(d_in, d_out, n_cal, n_hold) > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "reconstruction work exceeds the declared bound")


def _elements(d_in: int, d_out: int, n_cal: int, n_hold: int) -> int:
    return 3 * d_in * d_out + (n_cal + n_hold) * d_in


def _storage(d_in: int, d_out: int, n_cal: int, n_hold: int) -> int:
    return _elements(d_in, d_out, n_cal, n_hold) + 2 * d_in * d_in


def _serial(d_in: int, d_out: int) -> int:
    return 2 * d_in * d_in + 3 * d_in * d_out


def _work(d_in: int, d_out: int, n_cal: int, n_hold: int) -> int:
    rows = n_cal + n_hold
    return rows * d_in * (d_in + 2 * d_out) + 4 * d_in * d_in * d_out


def _derived(d_in: int, d_out: int, n_cal: int, n_hold: int, elements: int) -> dict[str, int]:
    return {
        "d_in": d_in,
        "d_out": d_out,
        "n_cal": n_cal,
        "n_hold": n_hold,
        "element_count": elements,
    }


def _compare(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> LayerReconstructionResult:
    weights = tuple(tuple(row) for row in resolved["weights"])
    candidate_a = tuple(tuple(row) for row in resolved["candidate_a"])
    candidate_b = tuple(tuple(row) for row in resolved["candidate_b"])
    calibration = tuple(tuple(row) for row in resolved["calibration"])
    held_out = tuple(tuple(row) for row in resolved["held_out"])
    first = _candidate_error(weights, candidate_a, calibration, held_out)
    second = _candidate_error(weights, candidate_b, calibration, held_out)
    return LayerReconstructionResult(
        weights=weights,
        candidate_a=candidate_a,
        candidate_b=candidate_b,
        calibration=calibration,
        held_out=held_out,
        d_in=len(weights),
        d_out=len(weights[0]),
        n_cal=len(calibration),
        n_hold=len(held_out),
        candidate_a_error=first,
        candidate_b_error=second,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(first, second, len(weights), len(weights[0]), len(calibration), len(held_out)),
    )


def _candidate_error(
    weights: Sequence[Sequence[float]],
    candidate: Sequence[Sequence[float]],
    calibration: Sequence[Sequence[float]],
    held_out: Sequence[Sequence[float]],
) -> CandidateError:
    difference = tuple(
        tuple(left - right for left, right in zip(row, other, strict=True))
        for row, other in zip(weights, candidate, strict=True)
    )
    calibration_direct = _direct_squared(calibration, difference)
    calibration_trace = _trace_squared(calibration, difference)
    held_direct = _direct_squared(held_out, difference)
    held_trace = _trace_squared(held_out, difference)
    mse = _weight_mse(difference)
    _require_finite(mse, calibration_direct, calibration_trace, held_direct, held_trace)
    return CandidateError(
        weight_mse=mse,
        calibration_direct=calibration_direct,
        calibration_trace=calibration_trace,
        calibration_agreement=_agrees(calibration_direct, calibration_trace),
        held_out_direct=held_direct,
        held_out_trace=held_trace,
        held_out_agreement=_agrees(held_direct, held_trace),
    )


def _direct_squared(
    activations: Sequence[Sequence[float]],
    difference: Sequence[Sequence[float]],
) -> float:
    squares: list[float] = []
    output_count = len(difference[0])
    for row in activations:
        for column in range(output_count):
            product = math.fsum(row[index] * difference[index][column] for index in range(len(row)))
            squares.append(product * product)
    return math.fsum(squares)


def _trace_squared(
    activations: Sequence[Sequence[float]],
    difference: Sequence[Sequence[float]],
) -> float:
    gram = _gram(activations)
    input_count = len(difference)
    output_count = len(difference[0])
    projected = [
        [
            math.fsum(gram[row][index] * difference[index][column] for index in range(input_count))
            for column in range(output_count)
        ]
        for row in range(input_count)
    ]
    diagonal = [
        math.fsum(
            difference[index][column] * projected[index][column] for index in range(input_count)
        )
        for column in range(output_count)
    ]
    return math.fsum(diagonal)


def _gram(activations: Sequence[Sequence[float]]) -> list[list[float]]:
    width = len(activations[0])
    gram = [[0.0 for _ in range(width)] for _ in range(width)]
    for row in activations:
        for left in range(width):
            for right in range(width):
                gram[left][right] += row[left] * row[right]
    return gram


def _weight_mse(difference: Sequence[Sequence[float]]) -> float:
    squares = [item * item for row in difference for item in row]
    return math.fsum(squares) / len(squares)


def _agrees(direct: float, trace: float) -> int:
    return 1 if math.isclose(direct, trace, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE) else 0


def _require_finite(*values: float) -> None:
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ContractViolation("INVALID_PARAMETER", "reconstruction arithmetic is not finite")


def _outputs(
    first: CandidateError,
    second: CandidateError,
    d_in: int,
    d_out: int,
    n_cal: int,
    n_hold: int,
) -> tuple[OutputValue, ...]:
    return (
        *_candidate_outputs("a", first),
        *_candidate_outputs("b", second),
        _count("d_in", d_in),
        _count("d_out", d_out),
        _count("n_cal", n_cal),
        _count("n_hold", n_hold),
    )


def _candidate_outputs(prefix: str, error: CandidateError) -> tuple[OutputValue, ...]:
    return (
        _finite(f"{prefix}_weight_mse", error.weight_mse),
        _finite(f"{prefix}_calibration_direct", error.calibration_direct),
        _finite(f"{prefix}_calibration_trace", error.calibration_trace),
        _count(f"{prefix}_calibration_agreement", error.calibration_agreement),
        _finite(f"{prefix}_held_out_direct", error.held_out_direct),
        _finite(f"{prefix}_held_out_trace", error.held_out_trace),
        _count(f"{prefix}_held_out_agreement", error.held_out_agreement),
    )


def _finite(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="value"),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
