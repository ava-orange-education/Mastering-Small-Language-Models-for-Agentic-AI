"""Projected hidden-state matching with feature-axis LayerNorm.

Active student rows are projected by a bias-free matrix, S = H_S[active] @ W.
Each active teacher row and projected student row is normalized with the
accepted population-variance LayerNorm primitive, using unit gamma, zero beta,
and the same epsilon inside the square root. Ignored rows are validated and
then omitted. MSE divides the summed row SSE by active_count * d_T.
Arithmetic is IEEE-754 binary64.

C06-M04, pp. 144-147, and the hidden-loss component of Code 6.2.py,
pp. 152-154, are the public references.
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
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import PROJECTED_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count
from utm_lab.estimates.normalization import layer_norm_row

_MAX_POSITIONS = 4
_MAX_TEACHER = 4
_MAX_STUDENT = 4
_MAX_MAGNITUDE = 8
_MAX_EPSILON = 8.0
_MAX_ELEMENTS = 32
_MAX_PROJECTION = 16
_MAX_NORMALIZATION = 16
_MAX_WORK = 24
_MAX_SERIAL = 24
_LABEL = "projected hidden-state matching"
_DERIVED_KEYS = (
    "positions",
    "teacher_width",
    "student_width",
    "active_count",
    "element_count",
)
_RECORDED_ASSUMPTIONS = (
    "The projection is bias-free and row-oriented: active student rows are multiplied by W shaped [d_S, d_T].",
    "The token mask is unshifted. Ignored rows are validated and then excluded from projection and loss.",
    "Feature-axis LayerNorm reuses the accepted population-variance row primitive with unit gamma and zero beta.",
    "Both sides use the same positive epsilon inside the square root. There is no learned affine parameter.",
    "Each row SSE sums squared differences of normalized features. MSE divides total SSE by active_count * d_T.",
    "Arithmetic is IEEE-754 binary64. Comparisons use relative and absolute tolerance 1e-12.",
    (
        "Bounds: 4 positions, teacher width 4, student width 4; magnitude 8; "
        "epsilon through 8; 32 input elements; projection products A*d_S*d_T at most 16; "
        "normalization products A*d_T*d_T at most 16; work is their sum, at most 24; "
        "serialized cells are A*(2+3*d_T)+4, at most 24."
    ),
)


class ProjectedMatchResult(BaseModel):
    """Active-row projection, normalized states, and the reduced matching loss."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    teacher_hidden: tuple[tuple[float, ...], ...]
    student_hidden: tuple[tuple[float, ...], ...]
    projection: tuple[tuple[float, ...], ...]
    mask: tuple[bool, ...]
    epsilon: float
    active_indices: tuple[int, ...]
    projected: tuple[tuple[float, ...], ...]
    normalized_teacher: tuple[tuple[float, ...], ...]
    normalized_student: tuple[tuple[float, ...], ...]
    row_sse: tuple[float, ...]
    active_count: StrictInt
    denominator: StrictInt
    total_sse: float
    mse: float
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_projected_hidden_state_matching(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate hidden states, projection, mask, and epsilon before any matmul."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    teacher = _matrix(supplied, "teacher_hidden")
    student = _matrix(supplied, "student_hidden")
    weight = _matrix(supplied, "projection")
    epsilon = _epsilon(supplied.get("epsilon") if "epsilon" in supplied else None, "epsilon" in supplied)
    mask = _mask(supplied, len(teacher))
    _compatible(teacher, student, weight)
    active = sum(1 for bit in mask if bit)
    teacher_width = len(teacher[0])
    student_width = len(student[0])
    elements = _bounds(len(teacher), teacher_width, student_width, active)
    _matches(claimed, len(teacher), teacher_width, student_width, active, elements)
    checked = _checked(
        experiment,
        {
            "teacher_hidden": teacher,
            "student_hidden": student,
            "projection": weight,
            "epsilon": epsilon,
            "positions": len(teacher),
            "teacher_width": teacher_width,
            "student_width": student_width,
            "active_count": active,
            "element_count": elements,
        },
    )
    checked["mask"] = mask
    return checked


def estimate_projected_hidden_state_matching(
    raw: Mapping[str, Any] | None = None,
) -> ProjectedMatchResult:
    """Validate a matching request, then project and normalize the active rows."""
    experiment = _descriptor()
    resolved = resolve_projected_hidden_state_matching(experiment, {} if raw is None else raw)
    return _estimate(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == PROJECTED_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged projected hidden-state descriptor is missing")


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


def _matrix(supplied: Mapping[str, Any], key: str) -> tuple[tuple[float, ...], ...]:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be a nonempty matrix")
    rows: list[tuple[float, ...]] = []
    width: int | None = None
    for row in value:
        parsed = _row(row, key)
        if width is None:
            width = len(parsed)
        elif len(parsed) != width:
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a ragged matrix")
        rows.append(parsed)
    return tuple(rows)


def _row(value: object, key: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a malformed row")
    return tuple(_cell(item, key) for item in value)


def _cell(item: object, key: str) -> float:
    if type(item) is bool or type(item) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", f"{key} contains a non-number")
    if type(item) is int and abs(item) > _MAX_MAGNITUDE:
        raise ContractViolation("INVALID_PARAMETER", f"{key} magnitude exceeds the declared bound")
    number = float(item)
    if not math.isfinite(number):
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects nonfinite values")
    if abs(number) > _MAX_MAGNITUDE:
        raise ContractViolation("INVALID_PARAMETER", f"{key} magnitude exceeds the declared bound")
    return number


def _epsilon(value: object, present: bool) -> float:
    if not present:
        raise ContractViolation("INVALID_PARAMETER", "epsilon is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "epsilon rejects explicit null")
    if type(value) is bool or type(value) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", "epsilon requires a float")
    if type(value) is int and abs(value) > _MAX_EPSILON:
        raise ContractViolation("INVALID_PARAMETER", "epsilon exceeds the declared bound")
    number = float(value)
    if not math.isfinite(number):
        raise ContractViolation("INVALID_PARAMETER", "epsilon rejects nonfinite values")
    if number > _MAX_EPSILON:
        raise ContractViolation("INVALID_PARAMETER", "epsilon exceeds the declared bound")
    if number <= 0.0:
        raise ContractViolation("INVALID_PARAMETER", "epsilon must be positive")
    return number


def _mask(supplied: Mapping[str, Any], positions: int) -> tuple[bool, ...]:
    if "mask" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "mask is required")
    value = supplied["mask"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "mask rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "mask must be a boolean sequence")
    if len(value) != positions:
        raise ContractViolation("INVALID_PARAMETER", "mask length does not match the teacher rows")
    if any(type(item) is not bool for item in value):
        raise ContractViolation("INVALID_PARAMETER", "mask contains a non-boolean")
    mask = tuple(bool(item) for item in value)
    if not any(mask):
        raise ContractViolation("INVALID_PARAMETER", "mask has no active positions")
    return mask


def _compatible(
    teacher: Sequence[Sequence[float]],
    student: Sequence[Sequence[float]],
    weight: Sequence[Sequence[float]],
) -> None:
    if len(student) != len(teacher):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "student_hidden row count does not match teacher_hidden",
        )
    if len(weight) != len(student[0]) or len(weight[0]) != len(teacher[0]):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "projection shape does not match the hidden states",
        )


def _bounds(positions: int, teacher_width: int, student_width: int, active: int) -> int:
    if positions > _MAX_POSITIONS:
        raise ContractViolation("INVALID_PARAMETER", "position count exceeds the declared bound")
    if teacher_width > _MAX_TEACHER:
        raise ContractViolation("INVALID_PARAMETER", "teacher width exceeds the declared bound")
    if student_width > _MAX_STUDENT:
        raise ContractViolation("INVALID_PARAMETER", "student width exceeds the declared bound")
    elements = positions * teacher_width + positions * student_width + student_width * teacher_width
    if elements > _MAX_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "input elements exceed the declared bound")
    projection = active * student_width * teacher_width
    if projection > _MAX_PROJECTION:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "projection intermediates exceed the declared bound",
        )
    normalization = active * teacher_width * teacher_width
    if normalization > _MAX_NORMALIZATION:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "normalization arithmetic exceeds the declared bound",
        )
    if projection + normalization > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "matching work exceeds the declared bound")
    if active * (2 + 3 * teacher_width) + 4 > _MAX_SERIAL:
        raise ContractViolation("INVALID_PARAMETER", "serialized matching exceeds the declared bound")
    return elements


def _matches(
    claimed: Mapping[str, Any],
    positions: int,
    teacher_width: int,
    student_width: int,
    active: int,
    elements: int,
) -> None:
    expected = {
        "positions": positions,
        "teacher_width": teacher_width,
        "student_width": student_width,
        "active_count": active,
        "element_count": elements,
    }
    messages = {
        "positions": "positions does not match the teacher rows",
        "teacher_width": "teacher_width does not match the teacher rows",
        "student_width": "student_width does not match the student rows",
        "active_count": "active_count does not match the mask",
        "element_count": "element_count does not match the supplied inputs",
    }
    for key, value in expected.items():
        if claimed[key] is not None and claimed[key] != value:
            raise ContractViolation("INVALID_PARAMETER", messages[key])


def _estimate(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> ProjectedMatchResult:
    teacher = tuple(tuple(float(item) for item in row) for row in resolved["teacher_hidden"])
    student = tuple(tuple(float(item) for item in row) for row in resolved["student_hidden"])
    weight = tuple(tuple(float(item) for item in row) for row in resolved["projection"])
    mask = tuple(bool(item) for item in resolved["mask"])
    epsilon = float(resolved["epsilon"])
    active_indices = tuple(index for index, bit in enumerate(mask) if bit)
    projected = _project(tuple(student[index] for index in active_indices), weight)
    normalized_teacher = _normalize_active(tuple(teacher[index] for index in active_indices), epsilon)
    normalized_student = _normalize_active(projected, epsilon)
    row_sse = tuple(
        _row_sse(left, right)
        for left, right in zip(normalized_teacher, normalized_student, strict=True)
    )
    total_sse = math.fsum(row_sse)
    denominator = len(active_indices) * len(teacher[0])
    mse = total_sse / denominator
    _require_finite((total_sse, mse))
    return ProjectedMatchResult(
        teacher_hidden=teacher,
        student_hidden=student,
        projection=weight,
        mask=mask,
        epsilon=epsilon,
        active_indices=active_indices,
        projected=projected,
        normalized_teacher=normalized_teacher,
        normalized_student=normalized_student,
        row_sse=row_sse,
        active_count=len(active_indices),
        denominator=denominator,
        total_sse=total_sse,
        mse=mse,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            len(active_indices),
            denominator,
            total_sse,
            mse,
            active_indices,
            projected,
            normalized_teacher,
            normalized_student,
            row_sse,
        ),
    )


def _project(
    rows: Sequence[Sequence[float]],
    weight: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    width = len(weight[0])
    projected = tuple(
        tuple(
            math.fsum(row[source] * weight[source][column] for source in range(len(row)))
            for column in range(width)
        )
        for row in rows
    )
    if any(not math.isfinite(value) for line in projected for value in line):
        raise ContractViolation("INVALID_PARAMETER", "projection arithmetic is not finite")
    return projected


def _normalize_active(
    rows: Sequence[Sequence[float]],
    epsilon: float,
) -> tuple[tuple[float, ...], ...]:
    return tuple(_normalize_row(row, epsilon) for row in rows)


def _normalize_row(row: Sequence[float], epsilon: float) -> tuple[float, ...]:
    width = len(row)
    return layer_norm_row(row, (1.0,) * width, (0.0,) * width, epsilon).output


def _row_sse(teacher: Sequence[float], student: Sequence[float]) -> float:
    total = math.fsum((left - right) ** 2 for left, right in zip(teacher, student, strict=True))
    if not math.isfinite(total):
        raise ContractViolation("INVALID_PARAMETER", "squared-error arithmetic is not finite")
    return total


def _require_finite(values: Sequence[float]) -> None:
    if any(not math.isfinite(value) for value in values):
        raise ContractViolation("INVALID_PARAMETER", "matching arithmetic is not finite")


def _outputs(
    active_count: int,
    denominator: int,
    total_sse: float,
    mse: float,
    active_indices: tuple[int, ...],
    projected: Sequence[Sequence[float]],
    normalized_teacher: Sequence[Sequence[float]],
    normalized_student: Sequence[Sequence[float]],
    row_sse: Sequence[float],
) -> tuple[OutputValue, ...]:
    return (
        _count("active_count", active_count),
        _count("denominator", denominator),
        _value("total_sse", total_sse),
        _value("mse", mse),
        _index_table("active_indices", active_indices),
        _feature_table("projected", active_indices, projected),
        _feature_table("normalized_teacher", active_indices, normalized_teacher),
        _feature_table("normalized_student", active_indices, normalized_student),
        _sse_table(active_indices, row_sse),
    )


def _value(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="value"),
    )


def _index_table(output_id: str, indices: Sequence[int]) -> OutputValue:
    rows = tuple((ScalarValue(state="finite", value=index, unit="index"),) for index in indices)
    return _table(output_id, ("position",), ("int",), rows)


def _feature_table(
    output_id: str,
    indices: Sequence[int],
    matrix: Sequence[Sequence[float]],
) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=position, unit="index"),
            ScalarValue(state="finite", value=feature, unit="index"),
            ScalarValue(state="finite", value=float(item), unit="value"),
        )
        for position, row in zip(indices, matrix, strict=True)
        for feature, item in enumerate(row)
    )
    return _table(output_id, ("position", "feature", "value"), ("int", "int", "finite_float"), rows)


def _sse_table(indices: Sequence[int], row_sse: Sequence[float]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=position, unit="index"),
            ScalarValue(state="finite", value=float(value), unit="value"),
        )
        for position, value in zip(indices, row_sse, strict=True)
    )
    return _table("row_sse", ("position", "sse"), ("int", "finite_float"), rows)


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    value_types: tuple[str, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=column_ids,
            columns=tuple(
                ColumnSpec(column_id=column_id, value_type=value_type, unit=None)  # type: ignore[arg-type]
                for column_id, value_type in zip(column_ids, value_types, strict=True)
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=64,
        ),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
