"""Score one synthetic workflow summary and apply separate admission gates.

C16-M11, p. 390, is the public reference. The basis-point encoding, caps,
exact arithmetic, and gate-reason ordering are supplementary. The score
does not execute, approve, or authorize anything.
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
from utm_lab.contracts.units import COMPOSITE_EXPERIMENT_ID

_METRICS = "metrics_bps"
_WEIGHTS = "weights_bps"
_GATES = "required_gates"
_COUNT = "component_count"
_METRIC_KEYS = (
    "task_success",
    "tool_reliability",
    "memory_quality",
    "policy_compliance",
    "cost",
    "latency",
)
_GATE_KEYS = ("safety", "privacy", "authorization")
_SIGNS = (1, 1, 1, 1, -1, -1)
_LIMIT = 10_000
_DENOMINATOR = 100_000_000
_ADMISSIBLE = "admissible"
_INADMISSIBLE = "inadmissible"
_STATUS_CODE = {_ADMISSIBLE: 1, _INADMISSIBLE: 2}


class CompositeScore(BaseModel):
    """Signed diagnostic score and a separate gate decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: StrictStr
    status_code: StrictInt
    terms: tuple[StrictInt, ...]
    numerator: StrictInt
    denominator: StrictInt
    diagnostic_score: float
    failed_gates: tuple[StrictStr, ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_composite_score(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate metrics, weights, and every gate before a lease."""
    unknown = set(supplied) - {_METRICS, _WEIGHTS, _GATES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    metrics = _components(supplied.get(_METRICS, _MISSING), _METRICS, _METRIC_KEYS)
    weights = _components(supplied.get(_WEIGHTS, _MISSING), _WEIGHTS, _METRIC_KEYS)
    gates = _gates(supplied.get(_GATES, _MISSING))
    _declared_count(supplied, len(metrics))
    return _checked(
        experiment,
        {
            _METRICS: list(metrics),
            _WEIGHTS: list(weights),
            _GATES: list(gates),
            _COUNT: len(metrics),
        },
    )


def estimate_composite_score(raw: Mapping[str, Any] | None = None) -> CompositeScore:
    """Resolve one summary, then score it without using the gates as weights."""
    experiment = _descriptor()
    resolved = resolve_composite_score(experiment, {} if raw is None else raw)
    return evaluate_composite_score(resolved)


def evaluate_composite_score(resolved: Mapping[str, Any]) -> CompositeScore:
    """Score a summary that has already passed validation."""
    metrics = tuple(int(value) for value in resolved[_METRICS])
    weights = tuple(int(value) for value in resolved[_WEIGHTS])
    gates = tuple(bool(value) for value in resolved[_GATES])
    terms = tuple(
        sign * metric * weight
        for sign, metric, weight in zip(_SIGNS, metrics, weights, strict=True)
    )
    numerator = sum(terms)
    failed = tuple(name for name, passed in zip(_GATE_KEYS, gates, strict=True) if not passed)
    status = _INADMISSIBLE if failed else _ADMISSIBLE
    score = numerator / _DENOMINATOR
    evidence = composite_evidence(status, numerator, score, terms, failed)
    return CompositeScore(
        status=status,
        status_code=_STATUS_CODE[status],
        terms=terms,
        numerator=numerator,
        denominator=_DENOMINATOR,
        diagnostic_score=score,
        failed_gates=failed,
        evidence=evidence,
        outputs=_outputs(status, terms, numerator, score, failed),
    )


def composite_evidence(
    status: str,
    numerator: int,
    score: float,
    terms: tuple[int, ...],
    failed: tuple[str, ...],
) -> str:
    """Join the signed terms with every failed gate in fixed order."""
    body = ",".join(str(term) for term in terms)
    reasons = ",".join(failed)
    return f"{status}|{numerator}|{score}|{body}|{reasons}"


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
        return tuple(_integer(value[key], f"{name}.{key}") for key in keys)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != len(keys):
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires six fields")
    return tuple(_integer(item, f"{name}.{key}") for key, item in zip(keys, value, strict=True))


def _gates(value: Any) -> tuple[bool, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "required_gates is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "required_gates rejects explicit null")
    if isinstance(value, Mapping):
        unknown = set(value) - set(_GATE_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "required_gates contains an unknown key")
        if any(key not in value for key in _GATE_KEYS):
            missing = next(key for key in _GATE_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"required_gates.{missing} is required")
        return tuple(_flag(value[key], f"required_gates.{key}") for key in _GATE_KEYS)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "required_gates requires three fields")
    return tuple(
        _flag(item, f"required_gates.{key}") for key, item in zip(_GATE_KEYS, value, strict=True)
    )


def _integer(value: Any, name: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if value < 0 or value > _LIMIT:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return value


def _flag(value: Any, name: str) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a bool")
    return value


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "component_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "component_count requires an int")
    if value != count:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "component_count does not match the supplied components",
        )


def _outputs(
    status: str,
    terms: tuple[int, ...],
    numerator: int,
    score: float,
    failed: tuple[str, ...],
) -> tuple[OutputValue, ...]:
    failed_names = set(failed)
    flags = tuple(
        (ScalarValue(state="finite", value=1 if name in failed_names else 0, unit="count"),)
        for name in _GATE_KEYS
    )
    term_rows = tuple(
        (ScalarValue(state="finite", value=term, unit="count"),) for term in terms
    )
    return (
        OutputValue(
            output_id="status",
            scalar=ScalarValue(state="finite", value=_STATUS_CODE[status], unit="count"),
        ),
        OutputValue(
            output_id="numerator",
            scalar=ScalarValue(state="finite", value=numerator, unit="count"),
        ),
        OutputValue(
            output_id="denominator",
            scalar=ScalarValue(state="finite", value=_DENOMINATOR, unit="count"),
        ),
        OutputValue(
            output_id="diagnostic_score",
            scalar=ScalarValue(state="finite", value=score, unit="score"),
        ),
        OutputValue(
            output_id="terms",
            table=TablePayload(
                column_ids=("numerator",),
                columns=(ColumnSpec(column_id="numerator", value_type="int", unit="count"),),
                rows=term_rows,
                total_count=len(term_rows),
                truncated=False,
                row_limit=len(_METRIC_KEYS),
            ),
        ),
        OutputValue(
            output_id="failed_gate_count",
            scalar=ScalarValue(state="finite", value=len(failed), unit="count"),
        ),
        OutputValue(
            output_id="gate_failures",
            table=TablePayload(
                column_ids=("failed",),
                columns=(ColumnSpec(column_id="failed", value_type="int", unit="count"),),
                rows=flags,
                total_count=len(flags),
                truncated=False,
                row_limit=len(_GATE_KEYS),
            ),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == COMPOSITE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged composite score descriptor is missing")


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
