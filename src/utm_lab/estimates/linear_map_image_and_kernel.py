"""Image and kernel of a finite integer row-vector map.

AB-M03 and AB-M04, Appendix B pp. 473-476, include the matrix example
on p. 474. The exact rational algorithm, basis convention, and finite
bounds are supplementary.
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
from utm_lab.contracts.units import IMAGE_EXPERIMENT_ID

_WEIGHTS = "weights"
_ROWS = "weight_rows"
_COLS = "weight_cols"
_SHAPE_MAX = 4
_INT_MIN = -100
_INT_MAX = 100
_BASIS_LIMIT = 16
_KNOWN = {_WEIGHTS, _ROWS, _COLS}
_Ratio = tuple[int, int]
_Basis = tuple[tuple[_Ratio, ...], ...]


class ImageKernel(BaseModel):
    """Exact rational image and kernel of one row-vector map."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weights: tuple[tuple[StrictInt, ...], ...]
    input_dimension: StrictInt
    output_dimension: StrictInt
    rank: StrictInt
    nullity: StrictInt
    injective: StrictInt
    surjective: StrictInt
    bijective: StrictInt
    pivot_columns: tuple[StrictInt, ...]
    free_columns: tuple[StrictInt, ...]
    image_basis: tuple[tuple[tuple[StrictInt, StrictInt], ...], ...]
    kernel_basis: tuple[tuple[tuple[StrictInt, StrictInt], ...], ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_image_kernel(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the weight matrix before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    weights = _matrix(supplied.get(_WEIGHTS, _MISSING))
    _declared(supplied, _ROWS, len(weights))
    _declared(supplied, _COLS, len(weights[0]))
    return _checked(
        experiment,
        {
            _WEIGHTS: [list(row) for row in weights],
            _ROWS: len(weights),
            _COLS: len(weights[0]),
        },
    )


def estimate_image_kernel(raw: Mapping[str, Any] | None = None) -> ImageKernel:
    """Resolve one matrix, then compute its image and kernel."""
    experiment = _descriptor()
    resolved = resolve_image_kernel(experiment, {} if raw is None else raw)
    return evaluate_image_kernel(resolved)


def evaluate_image_kernel(resolved: Mapping[str, Any]) -> ImageKernel:
    """Eliminate a matrix that has already passed validation."""
    weights = tuple(tuple(int(item) for item in row) for row in resolved[_WEIGHTS])
    pivots, free, image, kernel = _eliminate(weights)
    rank = len(pivots)
    nullity = len(weights) - rank
    injective = 1 if rank == len(weights) else 0
    surjective = 1 if rank == len(weights[0]) else 0
    bijective = 1 if injective and surjective else 0
    evidence = image_kernel_evidence(
        len(weights),
        len(weights[0]),
        rank,
        nullity,
        injective,
        surjective,
        bijective,
        image,
        kernel,
    )
    return ImageKernel(
        weights=weights,
        input_dimension=len(weights),
        output_dimension=len(weights[0]),
        rank=rank,
        nullity=nullity,
        injective=injective,
        surjective=surjective,
        bijective=bijective,
        pivot_columns=pivots,
        free_columns=free,
        image_basis=image,
        kernel_basis=kernel,
        evidence=evidence,
        outputs=_outputs(
            len(weights),
            len(weights[0]),
            rank,
            nullity,
            injective,
            surjective,
            bijective,
            image,
            kernel,
        ),
    )


def image_kernel_evidence(
    input_dimension: int,
    output_dimension: int,
    rank: int,
    nullity: int,
    injective: int,
    surjective: int,
    bijective: int,
    image: _Basis,
    kernel: _Basis,
) -> str:
    """Join the dimensions, flags, and ordered rational bases."""
    return (
        f"{input_dimension}|{output_dimension}|{rank}|{nullity}|"
        f"{injective}|{surjective}|{bijective}|{_basis(image)}|{_basis(kernel)}"
    )


def _eliminate(
    weights: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], tuple[int, ...], _Basis, _Basis]:
    input_dimension = len(weights)
    output_dimension = len(weights[0])
    matrix = [
        [Fraction(weights[column][row]) for column in range(input_dimension)]
        for row in range(output_dimension)
    ]
    pivot_row = 0
    pivot_columns: list[int] = []
    for column in range(input_dimension):
        selected = _pivot_row(matrix, pivot_row, column)
        if selected is None:
            continue
        if selected != pivot_row:
            matrix[pivot_row], matrix[selected] = matrix[selected], matrix[pivot_row]
        pivot = matrix[pivot_row][column]
        pivot_vector = matrix[pivot_row]
        for row in range(output_dimension):
            if row == pivot_row:
                continue
            factor = matrix[row][column] / pivot
            if factor == 0:
                continue
            matrix[row] = [
                value - factor * source
                for value, source in zip(matrix[row], pivot_vector, strict=True)
            ]
        matrix[pivot_row] = [value / pivot for value in pivot_vector]
        pivot_columns.append(column)
        pivot_row += 1
    pivots = tuple(pivot_columns)
    free = tuple(column for column in range(input_dimension) if column not in set(pivots))
    image = tuple(
        tuple((weights[pivot][coordinate], 1) for coordinate in range(output_dimension))
        for pivot in pivots
    )
    kernel = tuple(_kernel_vector(matrix, pivots, free_column, input_dimension) for free_column in free)
    return pivots, free, image, kernel


def _pivot_row(matrix: list[list[Fraction]], start: int, column: int) -> int | None:
    for row in range(start, len(matrix)):
        if matrix[row][column] != 0:
            return row
    return None


def _kernel_vector(
    matrix: list[list[Fraction]],
    pivots: tuple[int, ...],
    free_column: int,
    input_dimension: int,
) -> tuple[_Ratio, ...]:
    coordinates = [Fraction(0) for _ in range(input_dimension)]
    coordinates[free_column] = Fraction(1)
    for row, pivot in enumerate(pivots):
        coordinates[pivot] = -matrix[row][free_column]
    return tuple(_ratio(value) for value in coordinates)


def _ratio(value: Fraction) -> _Ratio:
    return (value.numerator, value.denominator)


def _basis(basis: _Basis) -> str:
    if not basis:
        return "empty"
    rows = []
    for row in basis:
        rows.append(",".join(f"{numerator}/{denominator}" for numerator, denominator in row))
    return ";".join(rows)


class _Missing:
    pass


_MISSING = _Missing()


def _matrix(value: Any) -> tuple[tuple[int, ...], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "weights is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "weights rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "weights requires a matrix")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "weights rejects an empty matrix")
    if len(value) > _SHAPE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "weights exceeds its bound")
    width: int | None = None
    rows: list[tuple[int, ...]] = []
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ContractViolation("INVALID_PARAMETER", "weights must contain rows")
        if len(row) == 0:
            raise ContractViolation("INVALID_PARAMETER", "weights rejects an empty matrix")
        if width is None:
            width = len(row)
            if width > _SHAPE_MAX:
                raise ContractViolation("INVALID_PARAMETER", "weights exceeds its bound")
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", "weights rejects a ragged matrix")
        rows.append(tuple(_integer(item) for item in row))
    return tuple(rows)


def _integer(value: Any) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "weights rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "weights requires an int")
    if value < _INT_MIN or value > _INT_MAX:
        raise ContractViolation("INVALID_PARAMETER", "weights is outside the integer domain")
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


def _basis_output(output_id: str, index_name: str, basis: _Basis) -> OutputValue:
    columns = (
        ColumnSpec(column_id=index_name, value_type="int", unit="1"),
        ColumnSpec(column_id="coordinate", value_type="int", unit="1"),
        ColumnSpec(column_id="numerator", value_type="int", unit="1"),
        ColumnSpec(column_id="denominator", value_type="int", unit="1"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="1"),
            ScalarValue(state="finite", value=coordinate, unit="1"),
            ScalarValue(state="finite", value=numerator, unit="1"),
            ScalarValue(state="finite", value=denominator, unit="1"),
        )
        for index, vector in enumerate(basis)
        for coordinate, (numerator, denominator) in enumerate(vector)
    )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(index_name, "coordinate", "numerator", "denominator"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_BASIS_LIMIT,
        ),
    )


def _outputs(
    input_dimension: int,
    output_dimension: int,
    rank: int,
    nullity: int,
    injective: int,
    surjective: int,
    bijective: int,
    image: _Basis,
    kernel: _Basis,
) -> tuple[OutputValue, ...]:
    return (
        _exact("input_dimension", input_dimension),
        _exact("output_dimension", output_dimension),
        _exact("rank", rank),
        _exact("nullity", nullity),
        _exact("injective", injective),
        _exact("surjective", surjective),
        _exact("bijective", bijective),
        _basis_output("image_basis", "basis_index", image),
        _basis_output("kernel_basis", "basis_index", kernel),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == IMAGE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged image and kernel descriptor is missing")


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
