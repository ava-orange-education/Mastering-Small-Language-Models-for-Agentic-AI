"""Shape ledger for raw Q, K, V projections and QK transpose scores.

AB-A01, Appendix B pp. 486-489, Figure B.2 p. 488, and AB-M11 p. 489
state the right-multiplication contract. The finite bounds, exact integer
fixture, and reporting order are supplementary. Raw scores stop before
scaling, masking, softmax, and value aggregation.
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
from utm_lab.contracts.units import LEDGER_EXPERIMENT_ID

_INPUTS = "inputs"
_QUERY = "query_weights"
_KEY = "key_weights"
_VALUE = "value_weights"
_INPUT_ROWS = "input_rows"
_INPUT_COLS = "input_cols"
_QUERY_COLS = "query_cols"
_KEY_COLS = "key_cols"
_VALUE_COLS = "value_cols"
_SHAPE_MAX = 4
_INT_MIN = -100
_INT_MAX = 100
_MATRIX_LIMIT = 16
_LEDGER_LIMIT = 8
_KNOWN = {
    _INPUTS,
    _QUERY,
    _KEY,
    _VALUE,
    _INPUT_ROWS,
    _INPUT_COLS,
    _QUERY_COLS,
    _KEY_COLS,
    _VALUE_COLS,
}
_Matrix = tuple[tuple[int, ...], ...]


class QkvLedger(BaseModel):
    """Exact Q, K, V and raw QK transpose scores, with their shapes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    inputs: tuple[tuple[StrictInt, ...], ...]
    query_weights: tuple[tuple[StrictInt, ...], ...]
    key_weights: tuple[tuple[StrictInt, ...], ...]
    value_weights: tuple[tuple[StrictInt, ...], ...]
    query: tuple[tuple[StrictInt, ...], ...]
    key: tuple[tuple[StrictInt, ...], ...]
    value: tuple[tuple[StrictInt, ...], ...]
    scores: tuple[tuple[StrictInt, ...], ...]
    shapes: tuple[tuple[StrictInt, StrictInt], ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_qkv_ledger(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every matrix before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    inputs = _matrix(supplied.get(_INPUTS, _MISSING), _INPUTS)
    query = _matrix(supplied.get(_QUERY, _MISSING), _QUERY)
    key = _matrix(supplied.get(_KEY, _MISSING), _KEY)
    value = _matrix(supplied.get(_VALUE, _MISSING), _VALUE)
    _compatible(inputs, query, key, value)
    _declared(supplied, _INPUT_ROWS, len(inputs))
    _declared(supplied, _INPUT_COLS, len(inputs[0]))
    _declared(supplied, _QUERY_COLS, len(query[0]))
    _declared(supplied, _KEY_COLS, len(key[0]))
    _declared(supplied, _VALUE_COLS, len(value[0]))
    return _checked(
        experiment,
        {
            _INPUTS: [list(row) for row in inputs],
            _QUERY: [list(row) for row in query],
            _KEY: [list(row) for row in key],
            _VALUE: [list(row) for row in value],
            _INPUT_ROWS: len(inputs),
            _INPUT_COLS: len(inputs[0]),
            _QUERY_COLS: len(query[0]),
            _KEY_COLS: len(key[0]),
            _VALUE_COLS: len(value[0]),
        },
    )


def estimate_qkv_ledger(raw: Mapping[str, Any] | None = None) -> QkvLedger:
    """Resolve one batch, then form the raw projections and scores."""
    experiment = _descriptor()
    resolved = resolve_qkv_ledger(experiment, {} if raw is None else raw)
    return evaluate_qkv_ledger(resolved)


def evaluate_qkv_ledger(resolved: Mapping[str, Any]) -> QkvLedger:
    """Project a batch that has already passed validation."""
    inputs = _copied(resolved[_INPUTS])
    query_weights = _copied(resolved[_QUERY])
    key_weights = _copied(resolved[_KEY])
    value_weights = _copied(resolved[_VALUE])
    query = _product(inputs, query_weights)
    key = _product(inputs, key_weights)
    value = _product(inputs, value_weights)
    scores = _scores(query, key)
    shapes = _shapes(inputs, query_weights, key_weights, value_weights, query, key, value, scores)
    evidence = ledger_evidence(
        shapes,
        query,
        key,
        value,
        scores,
        inputs,
        query_weights,
        key_weights,
        value_weights,
    )
    return QkvLedger(
        inputs=inputs,
        query_weights=query_weights,
        key_weights=key_weights,
        value_weights=value_weights,
        query=query,
        key=key,
        value=value,
        scores=scores,
        shapes=shapes,
        evidence=evidence,
        outputs=_outputs(
            shapes,
            query,
            key,
            value,
            scores,
            inputs,
            query_weights,
            key_weights,
            value_weights,
        ),
    )


def ledger_evidence(
    shapes: tuple[tuple[int, int], ...],
    query: _Matrix,
    key: _Matrix,
    value: _Matrix,
    scores: _Matrix,
    inputs: _Matrix,
    query_weights: _Matrix,
    key_weights: _Matrix,
    value_weights: _Matrix,
) -> str:
    """Join the ordered shapes, matrices, and first-column reconstructions."""
    shown = "|".join(f"{rows}x{cols}" for rows, cols in shapes)
    return (
        f"{shown}|{_shown(query)}|{_shown(key)}|{_shown(value)}|{_shown(scores)}|"
        f"{_column(inputs, query_weights)}|{_column(inputs, key_weights)}|"
        f"{_column(inputs, value_weights)}"
    )


def _product(left: _Matrix, right: _Matrix) -> _Matrix:
    rows: list[tuple[int, ...]] = []
    for left_row in left:
        cells = [
            sum(left_row[index] * right[index][column] for index in range(len(right)))
            for column in range(len(right[0]))
        ]
        rows.append(tuple(cells))
    return tuple(rows)


def _scores(query: _Matrix, key: _Matrix) -> _Matrix:
    rows: list[tuple[int, ...]] = []
    for query_row in query:
        cells = [
            sum(left * right for left, right in zip(query_row, key_row, strict=True))
            for key_row in key
        ]
        rows.append(tuple(cells))
    return tuple(rows)


def _shapes(
    inputs: _Matrix,
    query_weights: _Matrix,
    key_weights: _Matrix,
    value_weights: _Matrix,
    query: _Matrix,
    key: _Matrix,
    value: _Matrix,
    scores: _Matrix,
) -> tuple[tuple[int, int], ...]:
    return tuple(
        (len(matrix), len(matrix[0]))
        for matrix in (
            inputs,
            query_weights,
            key_weights,
            value_weights,
            query,
            key,
            value,
            scores,
        )
    )


def _shown(matrix: _Matrix) -> str:
    return ";".join(",".join(str(item) for item in row) for row in matrix)


def _column(inputs: _Matrix, weights: _Matrix) -> str:
    parts: list[str] = []
    for token, row in enumerate(inputs):
        factors = [row[index] * weights[index][0] for index in range(len(row))]
        shown = ",".join(str(item) for item in factors)
        parts.append(f"{token}:{shown}={sum(factors)}")
    return ";".join(parts)


def _copied(value: Any) -> _Matrix:
    return tuple(tuple(int(item) for item in row) for row in value)


class _Missing:
    pass


_MISSING = _Missing()


def _compatible(inputs: _Matrix, query: _Matrix, key: _Matrix, value: _Matrix) -> None:
    width = len(inputs[0])
    if len(query) != width:
        raise ContractViolation("INVALID_PARAMETER", "query_weights has an incompatible input width")
    if len(key) != width:
        raise ContractViolation("INVALID_PARAMETER", "key_weights has an incompatible input width")
    if len(value) != width:
        raise ContractViolation("INVALID_PARAMETER", "value_weights has an incompatible input width")
    if len(query[0]) != len(key[0]):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "query_weights and key_weights have unequal output widths",
        )


def _matrix(value: Any, key: str) -> _Matrix:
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


def _entries(output_id: str, matrix: _Matrix) -> OutputValue:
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
        for i, row in enumerate(matrix)
        for j, item in enumerate(row)
    )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=("row", "column", "value"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_MATRIX_LIMIT,
        ),
    )


def _ledger(shapes: tuple[tuple[int, int], ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="index", value_type="int", unit="1"),
        ColumnSpec(column_id="rows", value_type="int", unit="1"),
        ColumnSpec(column_id="cols", value_type="int", unit="1"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="1"),
            ScalarValue(state="finite", value=height, unit="1"),
            ScalarValue(state="finite", value=width, unit="1"),
        )
        for index, (height, width) in enumerate(shapes)
    )
    return OutputValue(
        output_id="shape_ledger",
        table=TablePayload(
            column_ids=("index", "rows", "cols"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_LEDGER_LIMIT,
        ),
    )


def _first(output_id: str, inputs: _Matrix, weights: _Matrix) -> OutputValue:
    columns = (
        ColumnSpec(column_id="token", value_type="int", unit="1"),
        ColumnSpec(column_id="input_index", value_type="int", unit="1"),
        ColumnSpec(column_id="factor", value_type="int", unit="1"),
        ColumnSpec(column_id="column_sum", value_type="int", unit="1"),
    )
    rows: list[tuple[ScalarValue, ScalarValue, ScalarValue, ScalarValue]] = []
    for token, row in enumerate(inputs):
        factors = [row[index] * weights[index][0] for index in range(len(row))]
        total = sum(factors)
        for index, factor in enumerate(factors):
            rows.append(
                (
                    ScalarValue(state="finite", value=token, unit="1"),
                    ScalarValue(state="finite", value=index, unit="1"),
                    ScalarValue(state="finite", value=factor, unit="1"),
                    ScalarValue(state="finite", value=total, unit="1"),
                )
            )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=("token", "input_index", "factor", "column_sum"),
            columns=columns,
            rows=tuple(rows),
            total_count=len(rows),
            truncated=False,
            row_limit=_MATRIX_LIMIT,
        ),
    )


def _outputs(
    shapes: tuple[tuple[int, int], ...],
    query: _Matrix,
    key: _Matrix,
    value: _Matrix,
    scores: _Matrix,
    inputs: _Matrix,
    query_weights: _Matrix,
    key_weights: _Matrix,
    value_weights: _Matrix,
) -> tuple[OutputValue, ...]:
    return (
        _ledger(shapes),
        _entries("query", query),
        _entries("key", key),
        _entries("value", value),
        _entries("scores", scores),
        _first("query_first_column", inputs, query_weights),
        _first("key_first_column", inputs, key_weights),
        _first("value_first_column", inputs, value_weights),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == LEDGER_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged QKV ledger descriptor is missing")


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
