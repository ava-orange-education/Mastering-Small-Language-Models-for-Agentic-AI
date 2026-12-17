"""Derive marginals and conditionals from a supplied joint distribution.

AC-M03 and AC-M05, Appendix C section 2, pp. 502-505, are the public
references. Basis-point encoding, caps, exact rational reporting, and
the explicit zero-marginal state are supplementary. The diagnostic does
not assume independence.
"""

from collections.abc import Mapping, Sequence
from fractions import Fraction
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
from utm_lab.contracts.units import JOINT_EXPERIMENT_ID

_X = "x_ids"
_Y = "y_ids"
_JOINT = "joint_masses_bps"
_X_COUNT = "x_count"
_Y_COUNT = "y_count"
_UNIT = 10_000
_ID_MAX = 65_535
_AXIS_MAX = 8
_CELL_LIMIT = 64
_ZERO = "zero_x_marginal"
_KNOWN = {_X, _Y, _JOINT, _X_COUNT, _Y_COUNT}
_Ratio = tuple[int, int]


class JointMass(BaseModel):
    """Ordered joint masses, both marginals, and Y given X."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x_ids: tuple[StrictInt, ...]
    y_ids: tuple[StrictInt, ...]
    joint_masses_bps: tuple[tuple[StrictInt, ...], ...]
    x_marginals_bps: tuple[StrictInt, ...]
    y_marginals_bps: tuple[StrictInt, ...]
    conditional_rows: tuple[tuple[_Ratio, ...] | None, ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_joint_mass(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the supplied joint before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    x_ids = _axis(supplied.get(_X, _MISSING), _X)
    y_ids = _axis(supplied.get(_Y, _MISSING), _Y)
    matrix = _matrix(supplied.get(_JOINT, _MISSING))
    if len(matrix) != len(x_ids):
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps does not match x_ids")
    if any(len(row) != len(y_ids) for row in matrix):
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps does not match y_ids")
    if sum(sum(row) for row in matrix) != _UNIT:
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps does not total 10000")
    _declared(supplied, _X_COUNT, len(x_ids))
    _declared(supplied, _Y_COUNT, len(y_ids))
    return _checked(
        experiment,
        {
            _X: list(x_ids),
            _Y: list(y_ids),
            _JOINT: [list(row) for row in matrix],
            _X_COUNT: len(x_ids),
            _Y_COUNT: len(y_ids),
        },
    )


def estimate_joint_mass(raw: Mapping[str, Any] | None = None) -> JointMass:
    """Resolve one joint distribution, then derive its conditionals."""
    experiment = _descriptor()
    resolved = resolve_joint_mass(experiment, {} if raw is None else raw)
    return evaluate_joint_mass(resolved)


def evaluate_joint_mass(resolved: Mapping[str, Any]) -> JointMass:
    """Read a joint distribution that has already passed validation."""
    x_ids = tuple(int(item) for item in resolved[_X])
    y_ids = tuple(int(item) for item in resolved[_Y])
    joint = tuple(tuple(int(cell) for cell in row) for row in resolved[_JOINT])
    x_marginals = tuple(sum(row) for row in joint)
    y_marginals = tuple(sum(row[column] for row in joint) for column in range(len(y_ids)))
    conditionals = tuple(
        None if mass == 0 else _ratios(row, mass) for row, mass in zip(joint, x_marginals, strict=True)
    )
    evidence = joint_evidence(x_ids, y_ids, joint, x_marginals, y_marginals, conditionals)
    return JointMass(
        x_ids=x_ids,
        y_ids=y_ids,
        joint_masses_bps=joint,
        x_marginals_bps=x_marginals,
        y_marginals_bps=y_marginals,
        conditional_rows=conditionals,
        evidence=evidence,
        outputs=_outputs(x_ids, y_ids, joint, x_marginals, y_marginals, conditionals),
    )


def joint_evidence(
    x_ids: tuple[int, ...],
    y_ids: tuple[int, ...],
    joint: tuple[tuple[int, ...], ...],
    x_marginals: tuple[int, ...],
    y_marginals: tuple[int, ...],
    conditionals: tuple[tuple[_Ratio, ...] | None, ...],
) -> str:
    """Join the ordered joint, both marginals, and each conditional row."""
    cells = ";".join(
        f"{x_id},{y_id}:{joint[row][column]}"
        for row, x_id in enumerate(x_ids)
        for column, y_id in enumerate(y_ids)
    )
    return (
        f"{cells}|{_pairs(x_ids, x_marginals)}|{_pairs(y_ids, y_marginals)}|"
        f"{_conditionals(x_ids, conditionals)}"
    )


def _ratios(row: tuple[int, ...], mass: int) -> tuple[_Ratio, ...]:
    return tuple((Fraction(cell, mass).numerator, Fraction(cell, mass).denominator) for cell in row)


def _pairs(identifiers: tuple[int, ...], masses: tuple[int, ...]) -> str:
    return ";".join(
        f"{identifier}:{mass}" for identifier, mass in zip(identifiers, masses, strict=True)
    )


def _conditionals(
    identifiers: tuple[int, ...],
    rows: tuple[tuple[_Ratio, ...] | None, ...],
) -> str:
    shown: list[str] = []
    for identifier, row in zip(identifiers, rows, strict=True):
        if row is None:
            shown.append(f"{identifier}:{_ZERO}")
            continue
        terms = ",".join(f"{numerator}/{denominator}" for numerator, denominator in row)
        shown.append(f"{identifier}:{terms}")
    return ";".join(shown)


class _Missing:
    pass


_MISSING = _Missing()


def _axis(value: Any, key: str) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects an empty list")
    if len(value) > _AXIS_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds its bound")
    rows = tuple(_identifier(item, key) for item in value)
    if len(rows) != len(set(rows)):
        raise ContractViolation("INVALID_PARAMETER", f"{key} contains a duplicate")
    return rows


def _identifier(value: Any, key: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0 or value > _ID_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the identifier domain")
    return value


def _matrix(value: Any) -> tuple[tuple[int, ...], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps requires a matrix")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps rejects an empty matrix")
    if len(value) > _AXIS_MAX:
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps exceeds its bound")
    width: int | None = None
    rows: list[tuple[int, ...]] = []
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps must contain lists")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps rejects a ragged matrix")
        if len(row) == 0 or len(row) > _AXIS_MAX:
            raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps exceeds its bound")
        rows.append(tuple(_cell(item) for item in row))
    return tuple(rows)


def _cell(value: Any) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps requires an int")
    if value < 0 or value > _UNIT:
        raise ContractViolation("INVALID_PARAMETER", "joint_masses_bps is outside the basis-point domain")
    return value


def _declared(supplied: Mapping[str, Any], key: str, count: int) -> None:
    if key not in supplied:
        return
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", f"{key} does not match the axis length")


def _finite(value: int, unit: str) -> ScalarValue:
    return ScalarValue(state="finite", value=value, unit=unit)


def _unavailable() -> ScalarValue:
    return ScalarValue(state="unavailable", reason_code=_ZERO, unit="1")


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    columns: tuple[ColumnSpec, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
    row_limit: int,
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=column_ids,
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=row_limit,
        ),
    )


def _joint_table(
    x_ids: tuple[int, ...],
    y_ids: tuple[int, ...],
    joint: tuple[tuple[int, ...], ...],
) -> OutputValue:
    columns = (
        ColumnSpec(column_id="x_index", value_type="int", unit="1"),
        ColumnSpec(column_id="x_id", value_type="int", unit="1"),
        ColumnSpec(column_id="y_index", value_type="int", unit="1"),
        ColumnSpec(column_id="y_id", value_type="int", unit="1"),
        ColumnSpec(column_id="mass_bps", value_type="int", unit="bps"),
    )
    rows = tuple(
        (
            _finite(row, "1"),
            _finite(x_id, "1"),
            _finite(column, "1"),
            _finite(y_id, "1"),
            _finite(joint[row][column], "bps"),
        )
        for row, x_id in enumerate(x_ids)
        for column, y_id in enumerate(y_ids)
    )
    return _table(
        "joint",
        ("x_index", "x_id", "y_index", "y_id", "mass_bps"),
        columns,
        rows,
        _CELL_LIMIT,
    )


def _marginal_table(output_id: str, axis: str, identifiers: tuple[int, ...], masses: tuple[int, ...]) -> OutputValue:
    index_id = "x_index" if axis == "x" else "y_index"
    name_id = "x_id" if axis == "x" else "y_id"
    columns = (
        ColumnSpec(column_id=index_id, value_type="int", unit="1"),
        ColumnSpec(column_id=name_id, value_type="int", unit="1"),
        ColumnSpec(column_id="mass_bps", value_type="int", unit="bps"),
    )
    rows = tuple(
        (_finite(index, "1"), _finite(identifier, "1"), _finite(mass, "bps"))
        for index, (identifier, mass) in enumerate(zip(identifiers, masses, strict=True))
    )
    return _table(output_id, (index_id, name_id, "mass_bps"), columns, rows, _AXIS_MAX)


def _status_table(
    x_ids: tuple[int, ...],
    conditionals: tuple[tuple[_Ratio, ...] | None, ...],
) -> OutputValue:
    columns = (
        ColumnSpec(column_id="x_index", value_type="int", unit="1"),
        ColumnSpec(column_id="x_id", value_type="int", unit="1"),
        ColumnSpec(column_id="state", value_type="tagged_scalar", unit="1"),
    )
    rows = tuple(
        (
            _finite(index, "1"),
            _finite(x_id, "1"),
            _finite(1, "1") if row is not None else _unavailable(),
        )
        for index, (x_id, row) in enumerate(zip(x_ids, conditionals, strict=True))
    )
    return _table(
        "conditional_rows",
        ("x_index", "x_id", "state"),
        columns,
        rows,
        _AXIS_MAX,
    )


def _terms_table(
    x_ids: tuple[int, ...],
    y_ids: tuple[int, ...],
    conditionals: tuple[tuple[_Ratio, ...] | None, ...],
) -> OutputValue:
    columns = (
        ColumnSpec(column_id="x_index", value_type="int", unit="1"),
        ColumnSpec(column_id="x_id", value_type="int", unit="1"),
        ColumnSpec(column_id="y_index", value_type="int", unit="1"),
        ColumnSpec(column_id="y_id", value_type="int", unit="1"),
        ColumnSpec(column_id="numerator", value_type="int", unit="1"),
        ColumnSpec(column_id="denominator", value_type="int", unit="1"),
    )
    rows: list[tuple[ScalarValue, ...]] = []
    for x_index, (x_id, row) in enumerate(zip(x_ids, conditionals, strict=True)):
        if row is None:
            continue
        for y_index, ((numerator, denominator), y_id) in enumerate(zip(row, y_ids, strict=True)):
            rows.append(
                (
                    _finite(x_index, "1"),
                    _finite(x_id, "1"),
                    _finite(y_index, "1"),
                    _finite(y_id, "1"),
                    _finite(numerator, "1"),
                    _finite(denominator, "1"),
                )
            )
    return _table(
        "conditional_terms",
        ("x_index", "x_id", "y_index", "y_id", "numerator", "denominator"),
        columns,
        tuple(rows),
        _CELL_LIMIT,
    )


def _outputs(
    x_ids: tuple[int, ...],
    y_ids: tuple[int, ...],
    joint: tuple[tuple[int, ...], ...],
    x_marginals: tuple[int, ...],
    y_marginals: tuple[int, ...],
    conditionals: tuple[tuple[_Ratio, ...] | None, ...],
) -> tuple[OutputValue, ...]:
    return (
        _joint_table(x_ids, y_ids, joint),
        _marginal_table("x_marginals", "x", x_ids, x_marginals),
        _marginal_table("y_marginals", "y", y_ids, y_marginals),
        _status_table(x_ids, conditionals),
        _terms_table(x_ids, y_ids, conditionals),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == JOINT_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged joint marginal descriptor is missing")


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
