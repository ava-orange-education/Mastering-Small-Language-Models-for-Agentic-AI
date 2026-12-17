"""Schema-violation rate for one synthetic reporting window.

C15-M02, p. 357, and the solved exercise, p. 366, are the public references.
The inclusive cap and the empty-window representation are supplementary.
Each generated response is counted once. A structurally rejected response
is included in both counts. No live validator is used.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import VIOLATION_EXPERIMENT_ID

_TOTAL = "total_responses"
_INVALID = "invalid_responses"
_FIELDS = (_TOTAL, _INVALID)
_COUNT_MAX = 10_000
_ZERO_TOTAL = "zero_total_responses"
_ROW_LIMIT = 1


class SchemaViolation(BaseModel):
    """Exact window counts and the dimensionless violation rate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_responses: StrictInt
    invalid_responses: StrictInt
    rate: StrictFloat | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_schema_violation(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate both counts before a lease."""
    unknown = set(supplied) - set(_FIELDS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    total = _count(supplied, _TOTAL)
    invalid = _count(supplied, _INVALID)
    if invalid > total:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "invalid_responses exceeds total_responses",
        )
    return _checked(experiment, {_TOTAL: total, _INVALID: invalid})


def estimate_schema_violation(raw: Mapping[str, Any] | None = None) -> SchemaViolation:
    """Resolve one window, then compute its violation rate."""
    experiment = _descriptor()
    resolved = resolve_schema_violation(experiment, {} if raw is None else raw)
    return evaluate_schema_violation(resolved)


def evaluate_schema_violation(resolved: Mapping[str, Any]) -> SchemaViolation:
    """Rate a window that has already passed validation."""
    total = resolved[_TOTAL]
    invalid = resolved[_INVALID]
    rate = None if total == 0 else invalid / total
    evidence = violation_evidence(total, invalid, rate)
    return SchemaViolation(
        total_responses=total,
        invalid_responses=invalid,
        rate=rate,
        evidence=evidence,
        outputs=_outputs(total, invalid, rate),
    )


def violation_evidence(total: int, invalid: int, rate: float | None) -> str:
    """Join the counts and either the rate or the empty-window reason."""
    shown = _ZERO_TOTAL if rate is None else str(rate)
    return f"{total}|{invalid}|{shown}"


def _count(supplied: Mapping[str, Any], key: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0 or value > _COUNT_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the declared range")
    return value


def _outputs(total: int, invalid: int, rate: float | None) -> tuple[OutputValue, ...]:
    if rate is None:
        cell = ScalarValue(state="unavailable", reason_code=_ZERO_TOTAL, unit="ratio")
    else:
        cell = ScalarValue(state="finite", value=rate, unit="ratio")
    return (
        _count_output(_TOTAL, total),
        _count_output(_INVALID, invalid),
        OutputValue(
            output_id="violation_rate",
            table=TablePayload(
                column_ids=("violation_rate",),
                columns=(
                    ColumnSpec(
                        column_id="violation_rate",
                        value_type="tagged_scalar",
                        unit="ratio",
                    ),
                ),
                rows=((cell,),),
                total_count=1,
                truncated=False,
                row_limit=_ROW_LIMIT,
            ),
        ),
    )


def _count_output(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == VIOLATION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged schema violation descriptor is missing")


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
