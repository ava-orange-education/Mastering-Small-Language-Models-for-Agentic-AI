"""Aggregate a finite indexed integer collection.

AA-M07 and AA-M08, Appendix A section 3, pp. 452-454, are the public
references. The finite integer bounds, zero-based indices, and tie-handling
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
from utm_lab.contracts.units import AGGREGATION_EXPERIMENT_ID

_VALUES = "values"
_COUNT = "value_count"
_LIST_MAX = 8
_INT_MIN = -100
_INT_MAX = 100
_EMPTY = "empty_domain"


class IndexedAggregation(BaseModel):
    """Exact sum and product, with every extremum index retained."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    values: tuple[StrictInt, ...]
    count: StrictInt
    total: StrictInt
    product: StrictInt
    minimum: StrictInt | None
    maximum: StrictInt | None
    argmin: tuple[StrictInt, ...] | None
    argmax: tuple[StrictInt, ...] | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_indexed_aggregation(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every integer before a lease."""
    unknown = set(supplied) - {_VALUES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    values = _integers(supplied.get(_VALUES, _MISSING))
    _declared_count(supplied, _COUNT, len(values))
    return _checked(experiment, {_VALUES: list(values), _COUNT: len(values)})


def estimate_indexed_aggregation(raw: Mapping[str, Any] | None = None) -> IndexedAggregation:
    """Resolve one collection, then aggregate it."""
    experiment = _descriptor()
    resolved = resolve_indexed_aggregation(experiment, {} if raw is None else raw)
    return evaluate_indexed_aggregation(resolved)


def evaluate_indexed_aggregation(resolved: Mapping[str, Any]) -> IndexedAggregation:
    """Aggregate a collection that has already passed validation."""
    values = tuple(int(item) for item in resolved[_VALUES])
    total = sum(values)
    product = 1
    for item in values:
        product *= item
    if values:
        minimum = min(values)
        maximum = max(values)
        argmin = tuple(index for index, item in enumerate(values) if item == minimum)
        argmax = tuple(index for index, item in enumerate(values) if item == maximum)
    else:
        minimum = None
        maximum = None
        argmin = None
        argmax = None
    evidence = aggregation_evidence(values, total, product, minimum, maximum, argmin, argmax)
    return IndexedAggregation(
        values=values,
        count=len(values),
        total=total,
        product=product,
        minimum=minimum,
        maximum=maximum,
        argmin=argmin,
        argmax=argmax,
        evidence=evidence,
        outputs=_outputs(values, total, product, minimum, maximum, argmin, argmax),
    )


def aggregation_evidence(
    values: tuple[int, ...],
    total: int,
    product: int,
    minimum: int | None,
    maximum: int | None,
    argmin: tuple[int, ...] | None,
    argmax: tuple[int, ...] | None,
) -> str:
    """Join the exact aggregates and the zero-based extremum indices."""
    indexed = ";".join(f"{index}:{item}" for index, item in enumerate(values))
    return (
        f"{len(values)}|{total}|{product}|{_shown(minimum)}|{_shown(maximum)}|"
        f"{_indices(argmin)}|{_indices(argmax)}|{indexed}"
    )


def _shown(value: int | None) -> str:
    return _EMPTY if value is None else str(value)


def _indices(values: tuple[int, ...] | None) -> str:
    return _EMPTY if values is None else ",".join(str(item) for item in values)


class _Missing:
    pass


_MISSING = _Missing()


def _integers(value: Any) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "values is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "values rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "values requires a list")
    if len(value) > _LIST_MAX:
        raise ContractViolation("INVALID_PARAMETER", "values exceeds its bound")
    return tuple(_integer(item) for item in value)


def _integer(value: Any) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "values rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "values requires an int")
    if value < _INT_MIN or value > _INT_MAX:
        raise ContractViolation("INVALID_PARAMETER", "values is outside the integer domain")
    return value


def _declared_count(supplied: Mapping[str, Any], key: str, count: int) -> None:
    if key not in supplied:
        return
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", f"{key} does not match the supplied rows")


def _exact(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="1"),
    )


def _indexed(values: tuple[int, ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="index", value_type="int", unit="1"),
        ColumnSpec(column_id="value", value_type="int", unit="1"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="1"),
            ScalarValue(state="finite", value=item, unit="1"),
        )
        for index, item in enumerate(values)
    )
    return OutputValue(
        output_id="indexed_values",
        table=TablePayload(
            column_ids=("index", "value"),
            columns=columns,
            rows=rows,
            total_count=len(values),
            truncated=False,
            row_limit=_LIST_MAX,
        ),
    )


def _extremum(output_id: str, value: int | None) -> OutputValue:
    if value is None:
        cell = ScalarValue(state="unavailable", reason_code=_EMPTY, unit="1")
    else:
        cell = ScalarValue(state="finite", value=value, unit="1")
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit="1"),),
            rows=((cell,),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _indices_output(output_id: str, indices: tuple[int, ...] | None) -> OutputValue:
    if indices is None:
        rows = ((ScalarValue(state="unavailable", reason_code=_EMPTY, unit="1"),),)
        total = 1
    else:
        rows = tuple((ScalarValue(state="finite", value=index, unit="1"),) for index in indices)
        total = len(indices)
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit="1"),),
            rows=rows,
            total_count=total,
            truncated=False,
            row_limit=_LIST_MAX,
        ),
    )


def _outputs(
    values: tuple[int, ...],
    total: int,
    product: int,
    minimum: int | None,
    maximum: int | None,
    argmin: tuple[int, ...] | None,
    argmax: tuple[int, ...] | None,
) -> tuple[OutputValue, ...]:
    return (
        _exact("count", len(values)),
        _exact("sum", total),
        _exact("product", product),
        _indexed(values),
        _extremum("minimum", minimum),
        _extremum("maximum", maximum),
        _indices_output("argmin", argmin),
        _indices_output("argmax", argmax),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == AGGREGATION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged indexed aggregation descriptor is missing")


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
