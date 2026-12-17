"""Tied linear readout for one supplementary feature dictionary.

G = D.T @ D. Each activity uses r = D @ s and readout = D.T @ r.
The supplied dictionary is not altered or renormalized. rank(G) <= d is
stated, not estimated. Arithmetic is IEEE-754 binary64.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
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
from utm_lab.contracts.units import FEATURE_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_DIMENSION = 4
_MAX_FEATURES = 4
_MAX_CASES = 4
_MAX_ABS_ENTRY = 1000.0
_MAX_INPUT_ELEMENTS = 16
_MAX_WORK = 100
_MAX_OUTPUT_ELEMENTS = 40
_UNIT_TOLERANCE = 1e-12
_LABEL = "deterministic tied-readout feature superposition"
_DERIVED_KEYS = ("dimension", "feature_count", "case_count")
_RECORDED_ASSUMPTIONS = (
    "The dictionary and activity fixtures are supplementary synthetic mathematics. Interpretation is limited to the tied linear readout.",
    "G = D.T @ D. For each activity s, r = D @ s and readout = D.T @ r. signed_error = readout - s. mse = mean(signed_error**2) over all m features.",
    "The readout is checked against G @ s with relative tolerance 1e-12 and absolute tolerance 1e-12. The supplied dictionary is not altered or renormalized.",
    "Each dictionary column has Euclidean norm within 1e-12 of 1. rank(G) <= d is a theoretical bound. No inverse or numerical rank is computed.",
    "Arithmetic is IEEE-754 binary64. Figure 3.8 is qualitative context only.",
    (
        "Bounds: d and m are 1 through 4; cases are 1 through 4; absolute entries at most 1000; "
        "input elements d*m+n*m at most 16; work d*m*m+n*(2*d*m+m*m+2*m) at most 100; "
        "output elements m*m+n*(d+2*m+1)+3 at most 40."
    ),
)


class FeatureSuperpositionResult(BaseModel):
    """Shared Gram matrix and one tied readout for every activity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gram: tuple[tuple[float, ...], ...]
    reconstructions: tuple[tuple[float, ...], ...]
    readouts: tuple[tuple[float, ...], ...]
    signed_errors: tuple[tuple[float, ...], ...]
    mse: tuple[float, ...]
    dictionary: tuple[tuple[float, ...], ...]
    activities: tuple[tuple[float, ...], ...]
    dimension: StrictInt
    feature_count: StrictInt
    case_count: StrictInt
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_feature_superposition(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one superposition request before forming the Gram matrix."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if "dictionary" in supplied:
        _matrix(supplied["dictionary"], "dictionary")
    if "activities" in supplied:
        _matrix(supplied["activities"], "activities")
    resolved = _checked(experiment, supplied)
    dictionary = _matrix(resolved["dictionary"], "dictionary")
    activities = _matrix(resolved["activities"], "activities")
    dimension, feature_count, case_count = _structure(dictionary, activities)
    if claimed["dimension"] is not None and claimed["dimension"] != dimension:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "dimension does not match the supplied dictionary",
        )
    if claimed["feature_count"] is not None and claimed["feature_count"] != feature_count:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "feature_count does not match the supplied dictionary",
        )
    if claimed["case_count"] is not None and claimed["case_count"] != case_count:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "case_count does not match the supplied activities",
        )
    _bounds(dimension, feature_count, case_count)
    _require_unit_columns(dictionary)
    resolved["dimension"] = dimension
    resolved["feature_count"] = feature_count
    resolved["case_count"] = case_count
    return _checked(experiment, resolved)


def estimate_feature_superposition(
    raw: Mapping[str, Any] | None = None,
) -> FeatureSuperpositionResult:
    """Validate raw or resolved inputs, then calculate the tied readouts."""
    experiment = _descriptor()
    resolved = resolve_feature_superposition(experiment, {} if raw is None else raw)
    dictionary = _matrix(resolved["dictionary"], "dictionary")
    activities = _matrix(resolved["activities"], "activities")
    dimension, feature_count, case_count = _structure(dictionary, activities)
    gram, reconstructions, readouts, errors, mse = _evaluate(dictionary, activities)
    return FeatureSuperpositionResult(
        gram=gram,
        reconstructions=reconstructions,
        readouts=readouts,
        signed_errors=errors,
        mse=mse,
        dictionary=dictionary,
        activities=activities,
        dimension=dimension,
        feature_count=feature_count,
        case_count=case_count,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            gram,
            reconstructions,
            readouts,
            errors,
            mse,
            dimension,
            feature_count,
            case_count,
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == FEATURE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged feature superposition descriptor is missing")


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


def _matrix(value: object, key: str) -> tuple[tuple[float, ...], ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a matrix")
    rows: list[tuple[float, ...]] = []
    width: int | None = None
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", f"{key} must be rectangular")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a ragged matrix")
        checked: list[float] = []
        for item in row:
            if type(item) is bool or type(item) not in {int, float}:
                raise ContractViolation("INVALID_PARAMETER", f"{key} contains a non-number")
            number = float(item)
            if not math.isfinite(number):
                raise ContractViolation("INVALID_PARAMETER", f"{key} rejects nonfinite values")
            if abs(number) > _MAX_ABS_ENTRY:
                raise ContractViolation(
                    "INVALID_PARAMETER",
                    f"{key} exceeds the declared magnitude bound",
                )
            checked.append(number)
        rows.append(tuple(checked))
    return tuple(rows)


def _structure(
    dictionary: Sequence[Sequence[float]],
    activities: Sequence[Sequence[float]],
) -> tuple[int, int, int]:
    dimension = len(dictionary)
    if dimension < 1:
        raise ContractViolation("INVALID_PARAMETER", "dimension must be positive")
    feature_count = len(dictionary[0])
    if feature_count < 1:
        raise ContractViolation("INVALID_PARAMETER", "feature count must be positive")
    case_count = len(activities)
    if case_count < 1:
        raise ContractViolation("INVALID_PARAMETER", "activity collection must be nonempty")
    if any(len(row) != feature_count for row in activities):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "activity width does not match the dictionary",
        )
    return dimension, feature_count, case_count


def _bounds(dimension: int, feature_count: int, case_count: int) -> None:
    if dimension > _MAX_DIMENSION:
        raise ContractViolation("INVALID_PARAMETER", "dimension exceeds the declared bound")
    if feature_count > _MAX_FEATURES:
        raise ContractViolation("INVALID_PARAMETER", "feature count exceeds the declared bound")
    if case_count > _MAX_CASES:
        raise ContractViolation("INVALID_PARAMETER", "case count exceeds the declared bound")
    inputs = dimension * feature_count + case_count * feature_count
    work = dimension * feature_count * feature_count + case_count * (
        2 * dimension * feature_count + feature_count * feature_count + 2 * feature_count
    )
    output = (
        feature_count * feature_count
        + case_count * (dimension + 2 * feature_count + 1)
        + 3
    )
    if inputs > _MAX_INPUT_ELEMENTS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "superposition inputs exceed the declared element bound",
        )
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "superposition work exceeds the declared bound")
    if output > _MAX_OUTPUT_ELEMENTS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "superposition output exceeds the declared bound",
        )


def _column_norms(dictionary: Sequence[Sequence[float]]) -> tuple[float, ...]:
    feature_count = len(dictionary[0])
    norms: list[float] = []
    for column in range(feature_count):
        total = 0.0
        for row in dictionary:
            total += row[column] * row[column]
        norms.append(math.sqrt(total))
    return tuple(norms)


def _require_unit_columns(dictionary: Sequence[Sequence[float]]) -> None:
    for norm in _column_norms(dictionary):
        if norm == 0.0:
            raise ContractViolation("INVALID_PARAMETER", "dictionary contains a zero column")
        if abs(norm - 1.0) > _UNIT_TOLERANCE:
            raise ContractViolation("INVALID_PARAMETER", "dictionary column is not unit length")


def _evaluate(
    dictionary: Sequence[Sequence[float]],
    activities: Sequence[Sequence[float]],
) -> tuple[
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
]:
    matrix = np.asarray(dictionary, dtype=np.float64)
    gram_matrix = matrix.T @ matrix
    reconstructions: list[tuple[float, ...]] = []
    readouts: list[tuple[float, ...]] = []
    errors: list[tuple[float, ...]] = []
    mse: list[float] = []
    for activity in activities:
        vector = np.asarray(activity, dtype=np.float64)
        reconstruction = matrix @ vector
        readout = matrix.T @ reconstruction
        check = gram_matrix @ vector
        if not _matches(readout, check):
            raise ContractViolation(
                "INVALID_PARAMETER",
                "tied readout disagrees with the Gram product",
            )
        signed_error = readout - vector
        reconstructions.append(_finite_vector(reconstruction))
        readouts.append(_finite_vector(readout))
        errors.append(_finite_vector(signed_error))
        mse.append(float(np.mean(np.square(signed_error))))
    gram = tuple(_finite_vector(row) for row in gram_matrix)
    if any(not math.isfinite(value) for value in mse):
        raise ContractViolation("INVALID_PARAMETER", "superposition arithmetic is outside the supported domain")
    return gram, tuple(reconstructions), tuple(readouts), tuple(errors), tuple(mse)


def _matches(readout: np.ndarray, check: np.ndarray) -> bool:
    return bool(np.allclose(readout, check, rtol=_UNIT_TOLERANCE, atol=_UNIT_TOLERANCE))


def _finite_vector(values: np.ndarray) -> tuple[float, ...]:
    row = tuple(float(item) for item in values.tolist())
    if any(not math.isfinite(item) for item in row):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "superposition arithmetic is outside the supported domain",
        )
    return row


def _outputs(
    gram: Sequence[Sequence[float]],
    reconstructions: Sequence[Sequence[float]],
    readouts: Sequence[Sequence[float]],
    errors: Sequence[Sequence[float]],
    mse: Sequence[float],
    dimension: int,
    feature_count: int,
    case_count: int,
) -> tuple[OutputValue, ...]:
    return (
        _square("gram", "value", gram),
        _cases("reconstructions", "coordinate", "value", reconstructions),
        _cases("readouts", "feature_index", "value", readouts),
        _cases("signed_errors", "feature_index", "value", errors),
        _mse(mse),
        _count("dimension", dimension),
        _count("feature_count", feature_count),
        _count("case_count", case_count),
    )


def _square(output_id: str, value_name: str, matrix: Sequence[Sequence[float]]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=row_index, unit="index"),
            ScalarValue(state="finite", value=column_index, unit="index"),
            ScalarValue(state="finite", value=item, unit=None),
        )
        for row_index, row in enumerate(matrix)
        for column_index, item in enumerate(row)
    )
    return _table(
        output_id,
        ("row_index", "column_index", value_name),
        ("int", "int", "finite_float"),
        rows,
    )


def _cases(
    output_id: str,
    axis_name: str,
    value_name: str,
    matrix: Sequence[Sequence[float]],
) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=case_index, unit="index"),
            ScalarValue(state="finite", value=axis_index, unit="index"),
            ScalarValue(state="finite", value=item, unit=None),
        )
        for case_index, row in enumerate(matrix)
        for axis_index, item in enumerate(row)
    )
    return _table(
        output_id,
        ("case_index", axis_name, value_name),
        ("int", "int", "finite_float"),
        rows,
    )


def _mse(values: Sequence[float]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=case_index, unit="index"),
            ScalarValue(state="finite", value=value, unit=None),
        )
        for case_index, value in enumerate(values)
    )
    return _table("mse", ("case_index", "mse"), ("int", "finite_float"), rows)


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
