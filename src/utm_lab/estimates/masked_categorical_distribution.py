"""Masked categorical distribution over caller-supplied logits.

C09-M04, Chapter 9 section 3, p. 218, and the solved exercise on p. 223 are
the public references. Figure 9.5, p. 219, is illustrative context. Admitted
positions use the Chapter 2 stable masked softmax. Forbidden probabilities are
exactly zero. Arithmetic is IEEE-754 binary64.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictInt

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import MASKED_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import masked_softmax

_MAX_ROW = 4
_MAX_ABS = 1000.0
_MAX_SPAN = 700.0
_MAX_WORK = 9
_MAX_SERIAL = 13
_TABLE_ROW_LIMIT = 64
_SUPPLIED_KEYS = ("logits", "mask", "row_count")
_RECORDED_ASSUMPTIONS = (
    "C09-M04, Chapter 9 section 3, is page 218. The solved exercise is page 223.",
    "Figure 9.5 on page 219 is illustrative context.",
    "The mask is caller-supplied. At least one position is admitted.",
    "The maximum and the exponential sum use admitted positions only.",
    "Forbidden probabilities are exactly zero. The Chapter 2 stable masked softmax is reused.",
    "Arithmetic is IEEE-754 binary64. Comparisons use relative and absolute tolerance 1e-12.",
    (
        "Bounds: row length 4; absolute logit 1000; admitted span 700; "
        "work row + 2*admitted at most 9; serialized 3*row + admitted at most 13."
    ),
)


class MaskedCategoricalResult(BaseModel):
    """Probabilities in input order, with the admitted count and their sum."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    logits: tuple[float, ...]
    mask: tuple[bool, ...]
    probabilities: tuple[float, ...]
    admitted_count: StrictInt
    probability_sum: float
    outputs: tuple[OutputValue, ...]


def resolve_masked_categorical(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate logits and the mask before normalization."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    logits = _logits(supplied)
    mask = _mask(supplied, len(logits))
    _declared_count(supplied, len(logits))
    _span(logits, mask)
    _resource_bounds(len(logits), sum(mask))
    return _checked(
        experiment,
        {
            "logits": logits,
            "mask": mask,
            "row_count": len(logits),
        },
    )


def estimate_masked_categorical(
    raw: Mapping[str, Any] | None = None,
) -> MaskedCategoricalResult:
    """Validate one masked row, then normalize the admitted logits."""
    experiment = _descriptor()
    resolved = resolve_masked_categorical(experiment, {} if raw is None else raw)
    logits = tuple(resolved["logits"])
    mask = tuple(resolved["mask"])
    probabilities = masked_softmax((logits,), (mask,))[0]
    total = math.fsum(probabilities)
    return MaskedCategoricalResult(
        logits=logits,
        mask=mask,
        probabilities=probabilities,
        admitted_count=sum(mask),
        probability_sum=total,
        outputs=_outputs(probabilities, sum(mask), total),
    )


def _span(logits: Sequence[float], mask: Sequence[bool]) -> None:
    admitted = [value for value, keep in zip(logits, mask, strict=True) if keep]
    if max(admitted) - min(admitted) > _MAX_SPAN:
        raise ContractViolation("INVALID_PARAMETER", "admitted span exceeds the declared bound")


def _resource_bounds(row_count: int, admitted_count: int) -> None:
    if row_count + 2 * admitted_count > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "categorical work exceeds the declared bound")
    if 3 * row_count + admitted_count > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized categorical output exceeds the declared bound",
        )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == MASKED_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged masked categorical descriptor is missing")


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


def _logits(supplied: Mapping[str, Any]) -> tuple[float, ...]:
    if "logits" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "logits is required")
    value = supplied["logits"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "logits rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "logits requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "logits must be a nonempty sequence")
    if len(value) > _MAX_ROW:
        raise ContractViolation("INVALID_PARAMETER", "row length exceeds the declared bound")
    return tuple(_logit(item) for item in value)


def _logit(value: Any) -> float:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "logits rejects explicit null")
    if type(value) is bool or type(value) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", "logits require an int or float")
    if type(value) is float and not math.isfinite(value):
        raise ContractViolation("INVALID_PARAMETER", "logits reject nonfinite values")
    if value > _MAX_ABS or value < -_MAX_ABS:
        raise ContractViolation("INVALID_PARAMETER", "logit magnitude exceeds the declared bound")
    return float(value)


def _mask(supplied: Mapping[str, Any], row_count: int) -> tuple[bool, ...]:
    if "mask" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "mask is required")
    value = supplied["mask"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "mask rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "mask requires a list")
    if len(value) != row_count:
        raise ContractViolation("INVALID_PARAMETER", "mask length does not match the logits")
    parsed: list[bool] = []
    for item in value:
        if type(item) is not bool:
            raise ContractViolation("INVALID_PARAMETER", "mask entries must be bools")
        parsed.append(item)
    if not any(parsed):
        raise ContractViolation("INVALID_PARAMETER", "mask admits no position")
    return tuple(parsed)


def _declared_count(supplied: Mapping[str, Any], row_count: int) -> None:
    if "row_count" not in supplied:
        return
    value = supplied["row_count"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "row_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "row_count requires an int")
    if value != row_count:
        raise ContractViolation("INVALID_PARAMETER", "row_count does not match the logits")


def _outputs(
    probabilities: Sequence[float],
    admitted_count: int,
    probability_sum: float,
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (ScalarValue(state="finite", value=probability, unit="1"),) for probability in probabilities
    )
    return (
        OutputValue(
            output_id="probabilities",
            table=TablePayload(
                column_ids=("probability",),
                columns=(ColumnSpec(column_id="probability", value_type="finite_float", unit="1"),),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_TABLE_ROW_LIMIT,
            ),
        ),
        OutputValue(
            output_id="admitted_count",
            scalar=ScalarValue(state="finite", value=admitted_count, unit="count"),
        ),
        OutputValue(
            output_id="probability_sum",
            scalar=ScalarValue(state="finite", value=probability_sum, unit="1"),
        ),
    )
