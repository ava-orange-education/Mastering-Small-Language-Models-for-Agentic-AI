"""Independent success probability for one fixed path of required stages.

C16-M01, p. 373, and the solved exercise, p. 391, are the public references.
Basis-point encoding, caps, and the exact representation are supplementary.
Successes are independent. There is no recovery.
"""

from collections.abc import Mapping, Sequence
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
from utm_lab.contracts.units import STAGE_EXPERIMENT_ID

_STAGES = "stages"
_COUNT = "stage_count"
_STAGE_MAX = 8
_BPS_MAX = 10_000
_SCALE = 10_000
_ROW_LIMIT = 8


class StageReliability(BaseModel):
    """Ordered stage probabilities and the exact unreduced path fraction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_count: StrictInt
    stages: tuple[StrictInt, ...]
    probability: StrictFloat
    numerator: StrictStr
    denominator: StrictStr
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_stage_reliability(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every stage before a lease, including stages after a zero."""
    unknown = set(supplied) - {_STAGES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    stages = _stages(supplied.get(_STAGES, _MISSING))
    _declared_count(supplied, len(stages))
    return _checked(experiment, {_STAGES: list(stages), _COUNT: len(stages)})


def estimate_stage_reliability(raw: Mapping[str, Any] | None = None) -> StageReliability:
    """Resolve one path, then multiply its independent stage probabilities."""
    experiment = _descriptor()
    resolved = resolve_stage_reliability(experiment, {} if raw is None else raw)
    return evaluate_stage_reliability(resolved)


def evaluate_stage_reliability(resolved: Mapping[str, Any]) -> StageReliability:
    """Multiply a path that has already passed validation."""
    stages = tuple(int(stage) for stage in resolved[_STAGES])
    numerator = 1
    for stage in stages:
        numerator *= stage
    denominator = _SCALE ** len(stages)
    probability = numerator / denominator
    evidence = stage_evidence(stages, probability, numerator, denominator)
    return StageReliability(
        stage_count=len(stages),
        stages=stages,
        probability=probability,
        numerator=str(numerator),
        denominator=str(denominator),
        evidence=evidence,
        outputs=_outputs(stages, probability),
    )


def stage_evidence(
    stages: tuple[int, ...],
    probability: float,
    numerator: int,
    denominator: int,
) -> str:
    """Join the ordered stages with the unreduced decimal numerator and denominator."""
    body = ",".join(str(stage) for stage in stages)
    return f"{len(stages)}|{probability}|{numerator}|{denominator}|{body}"


class _Missing:
    pass


_MISSING = _Missing()


def _stages(value: Any) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "stages is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "stages rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "stages requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "stages requires a row")
    if len(value) > _STAGE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "stages exceeds its bound")
    return tuple(_integer(item) for item in value)


def _integer(value: Any) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "stage_bps rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "stage_bps requires an int")
    if value < 0 or value > _BPS_MAX:
        raise ContractViolation("INVALID_PARAMETER", "stage_bps is outside the declared range")
    return value


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "stage_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "stage_count requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", "stage_count does not match the supplied stages")


def _outputs(stages: tuple[int, ...], probability: float) -> tuple[OutputValue, ...]:
    rows = tuple(
        (ScalarValue(state="finite", value=stage, unit="bps"),)
        for stage in stages
    )
    return (
        OutputValue(
            output_id="stage_count",
            scalar=ScalarValue(state="finite", value=len(stages), unit="count"),
        ),
        OutputValue(
            output_id="stages",
            table=TablePayload(
                column_ids=("stage_bps",),
                columns=(ColumnSpec(column_id="stage_bps", value_type="int", unit="bps"),),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_ROW_LIMIT,
            ),
        ),
        OutputValue(
            output_id="path_probability",
            scalar=ScalarValue(state="finite", value=probability, unit="ratio"),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == STAGE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged stage reliability descriptor is missing")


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
