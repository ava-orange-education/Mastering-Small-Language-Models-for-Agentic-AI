"""Expose a linear map through basis images and input-space probes.

AB-M03, Appendix B pp. 473-476, includes the matrix example on p. 474.
AB-M06 is pp. 477-479. AB-E02 is the supplementary numerical fixture
derived from that source matrix. The finite bounds and evidence ordering
are supplementary.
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
from utm_lab.contracts.units import LINEAR_EXPERIMENT_ID

_INPUTS = "inputs"
_WEIGHTS = "weights"
_INPUT_ROWS = "input_rows"
_INPUT_COLS = "input_cols"
_WEIGHT_ROWS = "weight_rows"
_WEIGHT_COLS = "weight_cols"
_SHAPE_MAX = 4
_INT_MIN = -100
_INT_MAX = 100
_VECTOR_LIMIT = 16
_OUTPUT_LIMIT = 16
_KNOWN = {
    _INPUTS,
    _WEIGHTS,
    _INPUT_ROWS,
    _INPUT_COLS,
    _WEIGHT_ROWS,
    _WEIGHT_COLS,
}


class LinearMap(BaseModel):
    """Both reconstructions of one exact integer linear map."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    inputs: tuple[tuple[StrictInt, ...], ...]
    weights: tuple[tuple[StrictInt, ...], ...]
    input_rows: StrictInt
    input_cols: StrictInt
    weight_rows: StrictInt
    weight_cols: StrictInt
    output_rows: StrictInt
    output_cols: StrictInt
    basis_images: tuple[tuple[StrictInt, ...], ...]
    probes: tuple[tuple[StrictInt, ...], ...]
    basis_output: tuple[tuple[StrictInt, ...], ...]
    probe_output: tuple[tuple[StrictInt, ...], ...]
    agreement: StrictInt
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_linear_map(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate both matrices before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    inputs = _matrix(supplied.get(_INPUTS, _MISSING), _INPUTS)
    weights = _matrix(supplied.get(_WEIGHTS, _MISSING), _WEIGHTS)
    if len(inputs[0]) != len(weights):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "inputs and weights have incompatible dimensions",
        )
    _declared(supplied, _INPUT_ROWS, len(inputs))
    _declared(supplied, _INPUT_COLS, len(inputs[0]))
    _declared(supplied, _WEIGHT_ROWS, len(weights))
    _declared(supplied, _WEIGHT_COLS, len(weights[0]))
    return _checked(
        experiment,
        {
            _INPUTS: [list(row) for row in inputs],
            _WEIGHTS: [list(row) for row in weights],
            _INPUT_ROWS: len(inputs),
            _INPUT_COLS: len(inputs[0]),
            _WEIGHT_ROWS: len(weights),
            _WEIGHT_COLS: len(weights[0]),
        },
    )


def estimate_linear_map(raw: Mapping[str, Any] | None = None) -> LinearMap:
    """Resolve one compatible pair, then reconstruct it both ways."""
    experiment = _descriptor()
    resolved = resolve_linear_map(experiment, {} if raw is None else raw)
    return evaluate_linear_map(resolved)


def evaluate_linear_map(resolved: Mapping[str, Any]) -> LinearMap:
    """Reconstruct a map that has already passed validation."""
    inputs = tuple(tuple(int(item) for item in row) for row in resolved[_INPUTS])
    weights = tuple(tuple(int(item) for item in row) for row in resolved[_WEIGHTS])
    images = tuple(row for row in weights)
    probes = _columns(weights)
    basis_output = _from_images(inputs, images)
    probe_output = _from_probes(inputs, probes)
    agreement = 1 if basis_output == probe_output else 0
    evidence = linear_evidence(inputs, weights, images, probes, basis_output, probe_output, agreement)
    return LinearMap(
        inputs=inputs,
        weights=weights,
        input_rows=len(inputs),
        input_cols=len(inputs[0]),
        weight_rows=len(weights),
        weight_cols=len(weights[0]),
        output_rows=len(inputs),
        output_cols=len(weights[0]),
        basis_images=images,
        probes=probes,
        basis_output=basis_output,
        probe_output=probe_output,
        agreement=agreement,
        evidence=evidence,
        outputs=_outputs(
            len(inputs),
            len(inputs[0]),
            len(weights),
            len(weights[0]),
            images,
            probes,
            basis_output,
            probe_output,
            agreement,
        ),
    )


def linear_evidence(
    inputs: tuple[tuple[int, ...], ...],
    weights: tuple[tuple[int, ...], ...],
    images: tuple[tuple[int, ...], ...],
    probes: tuple[tuple[int, ...], ...],
    basis_output: tuple[tuple[int, ...], ...],
    probe_output: tuple[tuple[int, ...], ...],
    agreement: int,
) -> str:
    """Join the ordered images, probes, and both output matrices."""
    return (
        f"{len(inputs)}x{len(inputs[0])}|{len(weights)}x{len(weights[0])}|"
        f"{len(basis_output)}x{len(basis_output[0])}|{_shown(images)}|{_shown(probes)}|"
        f"{_shown(basis_output)}|{_shown(probe_output)}|{agreement}"
    )


def _from_images(
    inputs: tuple[tuple[int, ...], ...],
    images: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    width = len(images[0])
    rows: list[tuple[int, ...]] = []
    for row in inputs:
        cells = [
            sum(row[index] * image[column] for index, image in enumerate(images))
            for column in range(width)
        ]
        rows.append(tuple(cells))
    return tuple(rows)


def _from_probes(
    inputs: tuple[tuple[int, ...], ...],
    probes: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    rows: list[tuple[int, ...]] = []
    for row in inputs:
        cells = [sum(left * right for left, right in zip(row, probe, strict=True)) for probe in probes]
        rows.append(tuple(cells))
    return tuple(rows)


def _columns(weights: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(row[column] for row in weights) for column in range(len(weights[0]))
    )


def _shown(matrix: tuple[tuple[int, ...], ...]) -> str:
    return ";".join(",".join(str(item) for item in row) for row in matrix)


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


def _coordinates(output_id: str, index_name: str, matrix: tuple[tuple[int, ...], ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id=index_name, value_type="int", unit="1"),
        ColumnSpec(column_id="coordinate", value_type="int", unit="1"),
        ColumnSpec(column_id="value", value_type="int", unit="1"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="1"),
            ScalarValue(state="finite", value=coordinate, unit="1"),
            ScalarValue(state="finite", value=item, unit="1"),
        )
        for index, vector in enumerate(matrix)
        for coordinate, item in enumerate(vector)
    )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(index_name, "coordinate", "value"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_VECTOR_LIMIT,
        ),
    )


def _matrix_output(output_id: str, matrix: tuple[tuple[int, ...], ...]) -> OutputValue:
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
            row_limit=_OUTPUT_LIMIT,
        ),
    )


def _outputs(
    input_rows: int,
    input_cols: int,
    weight_rows: int,
    weight_cols: int,
    images: tuple[tuple[int, ...], ...],
    probes: tuple[tuple[int, ...], ...],
    basis_output: tuple[tuple[int, ...], ...],
    probe_output: tuple[tuple[int, ...], ...],
    agreement: int,
) -> tuple[OutputValue, ...]:
    return (
        _exact("input_rows", input_rows),
        _exact("input_cols", input_cols),
        _exact("weight_rows", weight_rows),
        _exact("weight_cols", weight_cols),
        _exact("output_rows", input_rows),
        _exact("output_cols", weight_cols),
        _exact("agreement", agreement),
        _coordinates("basis_images", "basis_index", images),
        _coordinates("probes", "probe_index", probes),
        _matrix_output("basis_output", basis_output),
        _matrix_output("probe_output", probe_output),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == LINEAR_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged linear map descriptor is missing")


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
