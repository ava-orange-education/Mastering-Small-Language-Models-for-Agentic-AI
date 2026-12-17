"""Score a synthetic episode batch with the full, partial, and failed rubric.

C17-M07 and the solved exercise, p. 414, are the public references. The typed
episode representation, input cap, empty-batch contract, and separate
compliance counts are supplementary. The inputs are supplied outcomes.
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
from utm_lab.contracts.units import EPISODE_SUCCESS_EXPERIMENT_ID

_EPISODES = "episodes"
_COUNT = "episode_count"
_ROW_KEYS = ("episode_id", "outcome", "compliant")
_OUTCOMES = frozenset({"full", "partial", "failed"})
_LIST_MAX = 64
_ID_MAX = 16
_ZERO = "zero_episodes"
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)


class EpisodeSuccess(BaseModel):
    """Diagnostic rubric counts and separate compliance counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total: StrictInt
    full_count: StrictInt
    partial_count: StrictInt
    failed_count: StrictInt
    weighted_numerator: StrictInt
    weighted_denominator: StrictInt
    weighted_success: float | None
    full_success_rate: float | None
    violation_count: StrictInt
    violation_ids: tuple[StrictStr, ...]
    compliant_full_count: StrictInt
    compliant_partial_count: StrictInt
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_episode_success(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every episode row before a lease."""
    unknown = set(supplied) - {_EPISODES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    episodes = _episodes(supplied.get(_EPISODES, _MISSING))
    _declared_count(supplied, _COUNT, len(episodes))
    return _checked(
        experiment,
        {
            _EPISODES: [_row_text(row) for row in episodes],
            _COUNT: len(episodes),
        },
    )


def estimate_episode_success(raw: Mapping[str, Any] | None = None) -> EpisodeSuccess:
    """Resolve one outcome batch, then apply the diagnostic rubric."""
    experiment = _descriptor()
    resolved = resolve_episode_success(experiment, {} if raw is None else raw)
    return evaluate_episode_success(resolved)


def evaluate_episode_success(resolved: Mapping[str, Any]) -> EpisodeSuccess:
    """Score a batch that has already passed validation."""
    episodes = tuple(_resolved_episode(row) for row in resolved[_EPISODES])
    full_count = sum(1 for _episode, outcome, _compliant in episodes if outcome == "full")
    partial_count = sum(1 for _episode, outcome, _compliant in episodes if outcome == "partial")
    failed_count = sum(1 for _episode, outcome, _compliant in episodes if outcome == "failed")
    total = len(episodes)
    numerator = 2 * full_count + partial_count
    denominator = 2 * total
    weighted = None if total == 0 else numerator / denominator
    full_rate = None if total == 0 else full_count / total
    violations = tuple(episode for episode, _outcome, compliant in episodes if not compliant)
    compliant_full = sum(
        1 for _episode, outcome, compliant in episodes if compliant and outcome == "full"
    )
    compliant_partial = sum(
        1 for _episode, outcome, compliant in episodes if compliant and outcome == "partial"
    )
    evidence = episode_success_evidence(
        full_count,
        partial_count,
        failed_count,
        numerator,
        denominator,
        weighted,
        full_rate,
        violations,
        compliant_full,
        compliant_partial,
    )
    return EpisodeSuccess(
        total=total,
        full_count=full_count,
        partial_count=partial_count,
        failed_count=failed_count,
        weighted_numerator=0 if total == 0 else numerator,
        weighted_denominator=0 if total == 0 else denominator,
        weighted_success=weighted,
        full_success_rate=full_rate,
        violation_count=len(violations),
        violation_ids=violations,
        compliant_full_count=compliant_full,
        compliant_partial_count=compliant_partial,
        evidence=evidence,
        outputs=_outputs(
            total,
            full_count,
            partial_count,
            failed_count,
            0 if total == 0 else numerator,
            0 if total == 0 else denominator,
            weighted,
            full_rate,
            len(violations),
            compliant_full,
            compliant_partial,
        ),
    )


def episode_success_evidence(
    full_count: int,
    partial_count: int,
    failed_count: int,
    numerator: int,
    denominator: int,
    weighted: float | None,
    full_rate: float | None,
    violations: tuple[str, ...],
    compliant_full: int,
    compliant_partial: int,
) -> str:
    """Join the rubric ratio, both rates, and the noncompliant ids."""
    total = full_count + partial_count + failed_count
    weighted_shown = _ZERO if weighted is None else str(weighted)
    rate_shown = _ZERO if full_rate is None else str(full_rate)
    stored_numerator = 0 if total == 0 else numerator
    stored_denominator = 0 if total == 0 else denominator
    return (
        f"{total}|{full_count}|{partial_count}|{failed_count}|{stored_numerator}|"
        f"{stored_denominator}|{weighted_shown}|{rate_shown}|{len(violations)}|"
        f"{','.join(violations)}|{compliant_full}|{compliant_partial}"
    )


class _Missing:
    pass


_MISSING = _Missing()


def _episodes(value: Any) -> tuple[tuple[str, str, bool], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "episodes is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "episodes rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "episodes requires a list")
    if len(value) > _LIST_MAX:
        raise ContractViolation("INVALID_PARAMETER", "episodes exceeds its bound")
    parsed = tuple(_episode(item) for item in value)
    if len(parsed) != len({episode for episode, _outcome, _compliant in parsed}):
        raise ContractViolation("INVALID_PARAMETER", "duplicate episode id")
    return parsed


def _episode(value: Any) -> tuple[str, str, bool]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "episodes contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"episodes.{missing} is required")
        return _fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "episodes rows require three fields")
    return _fields(
        {"episode_id": value[0], "outcome": value[1], "compliant": value[2]},
        allow_token=True,
    )


def _fields(value: Mapping[str, Any], allow_token: bool) -> tuple[str, str, bool]:
    return (
        _identifier(value["episode_id"], "episode_id"),
        _outcome(value["outcome"]),
        _flag(value["compliant"], allow_token),
    )


def _row_text(row: tuple[str, str, bool]) -> list[str]:
    episode_id, outcome, compliant = row
    return [episode_id, outcome, "true" if compliant else "false"]


def _resolved_episode(row: Sequence[Any]) -> tuple[str, str, bool]:
    return _fields(
        {"episode_id": row[0], "outcome": row[1], "compliant": row[2]},
        allow_token=True,
    )


def _outcome(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "outcome rejects explicit null")
    if type(value) is not str or value not in _OUTCOMES:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "outcome must be full, partial, or failed",
        )
    return value


def _flag(value: Any, allow_token: bool) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "compliant rejects explicit null")
    if type(value) is bool:
        return value
    if allow_token and value in {"true", "false"}:
        return value == "true"
    raise ContractViolation("INVALID_PARAMETER", "compliant requires a bool")


def _identifier(value: Any, name: str) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{name} must be 1 to 16 characters from A-Za-z0-9_-",
        )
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


def _rate(value: float | None) -> ScalarValue:
    if value is None:
        return ScalarValue(state="unavailable", reason_code=_ZERO, unit="ratio")
    return ScalarValue(state="finite", value=value, unit="ratio")


def _count(output_id: str, value: int, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _rate_table(output_id: str, value: float | None) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit="ratio"),),
            rows=((_rate(value),),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _outputs(
    total: int,
    full_count: int,
    partial_count: int,
    failed_count: int,
    numerator: int,
    denominator: int,
    weighted: float | None,
    full_rate: float | None,
    violation_count: int,
    compliant_full: int,
    compliant_partial: int,
) -> tuple[OutputValue, ...]:
    return (
        _count("total", total, "count"),
        _count("full_count", full_count, "count"),
        _count("partial_count", partial_count, "count"),
        _count("failed_count", failed_count, "count"),
        _count("weighted_numerator", numerator, "credit"),
        _count("weighted_denominator", denominator, "credit"),
        _rate_table("weighted_success", weighted),
        _rate_table("full_success_rate", full_rate),
        _count("violation_count", violation_count, "count"),
        _count("compliant_full_count", compliant_full, "count"),
        _count("compliant_partial_count", compliant_partial, "count"),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == EPISODE_SUCCESS_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged weighted episode success descriptor is missing")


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
