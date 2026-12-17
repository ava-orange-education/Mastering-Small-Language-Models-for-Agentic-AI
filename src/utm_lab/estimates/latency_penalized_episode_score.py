"""Score one synthetic episode summary with a clipped latency penalty.

C17-A08 and Code 17.1.py, pp. 411-412, and C17-M06, pp. 412-413, are the
public references. The integer representation, bounds, and independent
mandatory-constraint flag are supplementary. The adapter does not run an episode.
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
from utm_lab.contracts.units import PENALIZED_EXPERIMENT_ID

_SUCCESS = "final_success"
_GATE = "mandatory_constraints_met"
_QUALITY = "quality_bps"
_WEIGHTS = "weights_bps"
_LATENCY = "total_latency_ms"
_REFERENCE = "latency_ref_ms"
_COUNT = "component_count"
_QUALITY_KEYS = ("plan", "retrieval", "tool", "consistency")
_WEIGHT_KEYS = ("success", "plan", "retrieval", "tool", "consistency", "latency")
_COMPONENT_COUNT = 6
_LIMIT = 10_000
_LATENCY_MAX = 1_000_000
_SCALE = 100_000_000
_ADMISSIBLE = "admissible"
_INADMISSIBLE = "inadmissible"
_STATUS_CODE = {_ADMISSIBLE: 1, _INADMISSIBLE: 2}


class PenalizedEpisodeScore(BaseModel):
    """Diagnostic score and a separate mandatory-constraint decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: StrictStr
    status_code: StrictInt
    qualities: tuple[StrictInt, ...]
    terms: tuple[StrictInt, ...]
    quality_sum: float
    normalized_penalty: float
    weighted_penalty: float
    numerator: StrictInt
    denominator: StrictInt
    diagnostic_score: float
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_penalized_score(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the whole summary before a lease."""
    unknown = set(supplied) - {_SUCCESS, _GATE, _QUALITY, _WEIGHTS, _LATENCY, _REFERENCE, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    final_success = _flag(supplied.get(_SUCCESS, _MISSING), _SUCCESS)
    constraints_met = _flag(supplied.get(_GATE, _MISSING), _GATE)
    qualities = _components(supplied.get(_QUALITY, _MISSING), _QUALITY, _QUALITY_KEYS)
    weights = _components(supplied.get(_WEIGHTS, _MISSING), _WEIGHTS, _WEIGHT_KEYS)
    total_latency = _bounded(supplied.get(_LATENCY, _MISSING), _LATENCY, 0, _LATENCY_MAX)
    reference = _bounded(supplied.get(_REFERENCE, _MISSING), _REFERENCE, 1, _LATENCY_MAX)
    if sum(weights[:-1]) <= 0:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "quality weights must include a positive weight",
        )
    _declared_count(supplied)
    return _checked(
        experiment,
        {
            _SUCCESS: final_success,
            _GATE: constraints_met,
            _QUALITY: list(qualities),
            _WEIGHTS: list(weights),
            _LATENCY: total_latency,
            _REFERENCE: reference,
            _COUNT: _COMPONENT_COUNT,
        },
    )


def estimate_penalized_score(raw: Mapping[str, Any] | None = None) -> PenalizedEpisodeScore:
    """Resolve one summary, then apply the latency-penalized rubric."""
    experiment = _descriptor()
    resolved = resolve_penalized_score(experiment, {} if raw is None else raw)
    return evaluate_penalized_score(resolved)


def evaluate_penalized_score(resolved: Mapping[str, Any]) -> PenalizedEpisodeScore:
    """Score a summary that has already passed validation."""
    final_success = bool(resolved[_SUCCESS])
    constraints_met = bool(resolved[_GATE])
    supplied = tuple(int(value) for value in resolved[_QUALITY])
    weights = tuple(int(value) for value in resolved[_WEIGHTS])
    total_latency = int(resolved[_LATENCY])
    reference = int(resolved[_REFERENCE])
    qualities = (10_000 if final_success else 0, *supplied)
    terms = tuple(
        quality * weight for quality, weight in zip(qualities, weights[:-1], strict=True)
    )
    quality_numerator = sum(terms)
    clipped = min(total_latency, reference)
    numerator = quality_numerator * reference - _LIMIT * weights[-1] * clipped
    denominator = _SCALE * reference
    score = numerator / denominator
    status = _ADMISSIBLE if constraints_met else _INADMISSIBLE
    quality_sum = quality_numerator / _SCALE
    normalized = clipped / reference
    weighted_penalty = (weights[-1] * clipped) / (_LIMIT * reference)
    evidence = penalized_evidence(
        status,
        qualities,
        terms,
        normalized,
        weighted_penalty,
        numerator,
        denominator,
        score,
    )
    return PenalizedEpisodeScore(
        status=status,
        status_code=_STATUS_CODE[status],
        qualities=qualities,
        terms=terms,
        quality_sum=quality_sum,
        normalized_penalty=normalized,
        weighted_penalty=weighted_penalty,
        numerator=numerator,
        denominator=denominator,
        diagnostic_score=score,
        evidence=evidence,
        outputs=_outputs(
            status,
            qualities,
            terms,
            quality_sum,
            normalized,
            weighted_penalty,
            numerator,
            denominator,
            score,
        ),
    )


def penalized_evidence(
    status: str,
    qualities: tuple[int, ...],
    terms: tuple[int, ...],
    normalized: float,
    weighted_penalty: float,
    numerator: int,
    denominator: int,
    score: float,
) -> str:
    """Join the ordered components, penalty, and unreduced score."""
    return (
        f"{status}|{','.join(str(item) for item in qualities)}|"
        f"{','.join(str(item) for item in terms)}|{normalized}|{weighted_penalty}|"
        f"{numerator}|{denominator}|{score}"
    )


class _Missing:
    pass


_MISSING = _Missing()


def _components(value: Any, name: str, keys: tuple[str, ...]) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if isinstance(value, Mapping):
        unknown = set(value) - set(keys)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", f"{name} contains an unknown key")
        if any(key not in value for key in keys):
            missing = next(key for key in keys if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"{name}.{missing} is required")
        return tuple(_integer(value[key], f"{name}.{key}", 0, _LIMIT) for key in keys)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != len(keys):
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires {len(keys)} fields")
    return tuple(
        _integer(item, f"{name}.{key}", 0, _LIMIT) for key, item in zip(keys, value, strict=True)
    )


def _bounded(value: Any, name: str, low: int, high: int) -> int:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    return _integer(value, name, low, high)


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if value < low or value > high:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return value


def _flag(value: Any, name: str) -> bool:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a bool")
    return value


def _declared_count(supplied: Mapping[str, Any]) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "component_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "component_count requires an int")
    if value != _COMPONENT_COUNT:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "component_count does not match the supplied components",
        )


def _rows(values: tuple[int, ...], unit: str) -> tuple[tuple[ScalarValue, ...], ...]:
    return tuple((ScalarValue(state="finite", value=item, unit=unit),) for item in values)


def _scalar(output_id: str, value: Any, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _table(output_id: str, values: tuple[int, ...], unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="int", unit=unit),),
            rows=_rows(values, unit),
            total_count=len(values),
            truncated=False,
            row_limit=len(values),
        ),
    )


def _outputs(
    status: str,
    qualities: tuple[int, ...],
    terms: tuple[int, ...],
    quality_sum: float,
    normalized: float,
    weighted_penalty: float,
    numerator: int,
    denominator: int,
    score: float,
) -> tuple[OutputValue, ...]:
    return (
        _scalar("status", _STATUS_CODE[status], "count"),
        _table("qualities", qualities, "bps"),
        _table("terms", terms, "count"),
        _scalar("quality_sum", quality_sum, "ratio"),
        _scalar("normalized_penalty", normalized, "ratio"),
        _scalar("weighted_penalty", weighted_penalty, "ratio"),
        _scalar("numerator", numerator, "count"),
        _scalar("denominator", denominator, "count"),
        _scalar("diagnostic_score", score, "score"),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == PENALIZED_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged latency-penalized score descriptor is missing")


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
