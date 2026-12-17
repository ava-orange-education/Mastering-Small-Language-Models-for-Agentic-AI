"""Multiply two finite rectangular integer matrices.

AB-M10, Appendix B section 5, pp. 483-489, and Figure B.1, p. 484, state
the row-by-column rule. AB-E01, pp. 490-491, is the worked example. The
attribution, numeric bounds, evidence ordering, and operation-count
conventions are supplementary.
"""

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
from utm_lab.contracts.units import PRODUCT_EXPERIMENT_ID

_LEFT = "left"
_RIGHT = "right"
_LEFT_ROWS = "left_rows"
_LEFT_COLS = "left_cols"
_RIGHT_ROWS = "right_rows"
_RIGHT_COLS = "right_cols"
_SHAPE_MAX = 4
_INT_MIN = -100
_INT_MAX = 100
_ENTRY_LIMIT = 16
_TERM_LIMIT = 64
_KNOWN = {_LEFT, _RIGHT, _LEFT_ROWS, _LEFT_COLS, _RIGHT_ROWS, _RIGHT_COLS}


class RectangularProduct(BaseModel):
    """Exact integer product and the direct algorithm's operation counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    left: tuple[tuple[StrictInt, ...], ...]
    right: tuple[tuple[StrictInt, ...], ...]
    left_rows: StrictInt
    left_cols: StrictInt
    right_rows: StrictInt
    right_cols: StrictInt
    contraction: StrictInt
    output_rows: StrictInt
    output_cols: StrictInt
    multiplication_count: StrictInt
    addition_count: StrictInt
    product: tuple[tuple[StrictInt, ...], ...]
    terms: tuple[tuple[StrictInt, StrictInt, StrictInt, StrictInt], ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_rectangular_product(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate both matrices before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    left = _matrix(supplied.get(_LEFT, _MISSING), _LEFT)
    right = _matrix(supplied.get(_RIGHT, _MISSING), _RIGHT)
    if len(left[0]) != len(right):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "left and right have incompatible dimensions",
        )
    _declared(supplied, _LEFT_ROWS, len(left))
    _declared(supplied, _LEFT_COLS, len(left[0]))
    _declared(supplied, _RIGHT_ROWS, len(right))
    _declared(supplied, _RIGHT_COLS, len(right[0]))
    return _checked(
        experiment,
        {
            _LEFT: [list(row) for row in left],
            _RIGHT: [list(row) for row in right],
            _LEFT_ROWS: len(left),
            _LEFT_COLS: len(left[0]),
            _RIGHT_ROWS: len(right),
            _RIGHT_COLS: len(right[0]),
        },
    )


def estimate_rectangular_product(
    raw: Mapping[str, Any] | None = None,
) -> RectangularProduct:
    """Resolve one compatible pair, then multiply it."""
    experiment = _descriptor()
    resolved = resolve_rectangular_product(experiment, {} if raw is None else raw)
    return evaluate_rectangular_product(resolved)


def evaluate_rectangular_product(resolved: Mapping[str, Any]) -> RectangularProduct:
    """Multiply a pair that has already passed validation."""
    left = tuple(tuple(int(item) for item in row) for row in resolved[_LEFT])
    right = tuple(tuple(int(item) for item in row) for row in resolved[_RIGHT])
    product, terms = _multiply(left, right)
    rows = len(left)
    shared = len(left[0])
    columns = len(right[0])
    multiplications = rows * shared * columns
    additions = rows * columns * (shared - 1)
    evidence = product_evidence(
        left,
        right,
        product,
        terms,
        multiplications,
        additions,
    )
    return RectangularProduct(
        left=left,
        right=right,
        left_rows=rows,
        left_cols=shared,
        right_rows=len(right),
        right_cols=columns,
        contraction=shared,
        output_rows=rows,
        output_cols=columns,
        multiplication_count=multiplications,
        addition_count=additions,
        product=product,
        terms=terms,
        evidence=evidence,
        outputs=_outputs(
            rows,
            shared,
            len(right),
            columns,
            multiplications,
            additions,
            product,
            terms,
        ),
    )


def product_evidence(
    left: tuple[tuple[int, ...], ...],
    right: tuple[tuple[int, ...], ...],
    product: tuple[tuple[int, ...], ...],
    terms: tuple[tuple[int, int, int, int], ...],
    multiplications: int,
    additions: int,
) -> str:
    """Join the shapes, counts, product, and ordered scalar products."""
    shared = len(left[0])
    matrix = ";".join(",".join(str(item) for item in row) for row in product)
    factors = ";".join(f"{row},{column},{index}:{factor}" for row, column, index, factor in terms)
    return (
        f"{len(left)}x{shared}|{len(right)}x{len(right[0])}|{len(product)}x{len(product[0])}|"
        f"{shared}|{multiplications}|{additions}|{matrix}|{factors}"
    )


def _multiply(
    left: tuple[tuple[int, ...], ...],
    right: tuple[tuple[int, ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, int, int, int], ...]]:
    rows: list[tuple[int, ...]] = []
    terms: list[tuple[int, int, int, int]] = []
    for i, left_row in enumerate(left):
        cells: list[int] = []
        for j in range(len(right[0])):
            factors = [left_row[t] * right[t][j] for t in range(len(left_row))]
            cells.append(sum(factors))
            terms.extend((i, j, t, factor) for t, factor in enumerate(factors))
        rows.append(tuple(cells))
    return tuple(rows), tuple(terms)


class _Missing:
    pass


_MISSING = _Missing()


def _matrix(value: Any, key: str) -> tuple[tuple[int, ...], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a matrix")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects an empty matrix")
    if len(value) > _SHAPE_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds its bound")
    width: int | None = None
    rows: list[tuple[int, ...]] = []
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ContractViolation("INVALID_PARAMETER", f"{key} must contain rows")
        if len(row) == 0:
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects an empty matrix")
        if width is None:
            width = len(row)
            if width > _SHAPE_MAX:
                raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds its bound")
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a ragged matrix")
        rows.append(tuple(_integer(item, key) for item in row))
    return tuple(rows)


def _integer(value: Any, key: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < _INT_MIN or value > _INT_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the integer domain")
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
        raise ContractViolation("INVALID_PARAMETER", f"{key} does not match the matrix shape")


def _exact(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="1"),
    )


def _entries(product: tuple[tuple[int, ...], ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="row", value_type="int", unit="1"),
        ColumnSpec(column_id="column", value_type="int", unit="1"),
        ColumnSpec(column_id="value", value_type="int", unit="1"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=i, unit="1"),
            ScalarValue(state="finite", value=j, unit="1"),
            ScalarValue(state="finite", value=item, unit="1"),
        )
        for i, row in enumerate(product)
        for j, item in enumerate(row)
    )
    return OutputValue(
        output_id="product_entries",
        table=TablePayload(
            column_ids=("row", "column", "value"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_ENTRY_LIMIT,
        ),
    )


def _terms(terms: tuple[tuple[int, int, int, int], ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="row", value_type="int", unit="1"),
        ColumnSpec(column_id="column", value_type="int", unit="1"),
        ColumnSpec(column_id="term_index", value_type="int", unit="1"),
        ColumnSpec(column_id="factor", value_type="int", unit="1"),
    )
    rows = tuple(
        tuple(ScalarValue(state="finite", value=item, unit="1") for item in term) for term in terms
    )
    return OutputValue(
        output_id="scalar_products",
        table=TablePayload(
            column_ids=("row", "column", "term_index", "factor"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TERM_LIMIT,
        ),
    )


def _outputs(
    left_rows: int,
    left_cols: int,
    right_rows: int,
    right_cols: int,
    multiplications: int,
    additions: int,
    product: tuple[tuple[int, ...], ...],
    terms: tuple[tuple[int, int, int, int], ...],
) -> tuple[OutputValue, ...]:
    return (
        _exact("left_rows", left_rows),
        _exact("left_cols", left_cols),
        _exact("right_rows", right_rows),
        _exact("right_cols", right_cols),
        _exact("contraction", left_cols),
        _exact("output_rows", left_rows),
        _exact("output_cols", right_cols),
        _exact("multiplication_count", multiplications),
        _exact("addition_count", additions),
        _entries(product),
        _terms(terms),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == PRODUCT_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged rectangular product descriptor is missing")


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
