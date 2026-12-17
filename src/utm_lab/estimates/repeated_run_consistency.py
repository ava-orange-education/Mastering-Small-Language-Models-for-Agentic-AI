"""Measure group consistency from supplied symmetric run similarities.

C17-M03, p. 408, and the solved exercise, p. 415, are the public references.
The basis-point encoding, caps, canonical pair order, and insufficient-run
representation are supplementary. The inputs are judgments, not trajectories.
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
from utm_lab.contracts.units import CONSISTENCY_EXPERIMENT_ID

_TASK = "task_id"
_RUNS = "run_ids"
_PAIRS = "pairs"
_RUN_COUNT = "run_count"
_PAIR_COUNT = "pair_count"
_ROW_KEYS = ("run_a_id", "run_b_id", "similarity_bps")
_RUN_MAX = 8
_PAIR_MAX = 28
_ID_MAX = 16
_SIMILARITY_MAX = 10_000
_SCALE = 10_000
_INSUFFICIENT = "insufficient_runs"
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)


class RunConsistency(BaseModel):
    """Canonical pair similarities and one descriptive group score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: StrictStr
    run_ids: tuple[StrictStr, ...]
    run_count: StrictInt
    pair_count: StrictInt
    canonical: tuple[tuple[StrictStr, StrictStr, StrictInt], ...]
    numerator: StrictInt
    denominator: StrictInt
    consistency: float | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_run_consistency(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every run and pair before a lease."""
    unknown = set(supplied) - {_TASK, _RUNS, _PAIRS, _RUN_COUNT, _PAIR_COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    task_id = _identifier(supplied.get(_TASK, _MISSING), _TASK)
    runs = _runs(supplied.get(_RUNS, _MISSING))
    pairs = _pairs(supplied.get(_PAIRS, _MISSING))
    _complete(runs, pairs)
    _declared_count(supplied, _RUN_COUNT, len(runs))
    _declared_count(supplied, _PAIR_COUNT, len(pairs))
    return _checked(
        experiment,
        {
            _TASK: task_id,
            _RUNS: list(runs),
            _PAIRS: [_row_text(row) for row in pairs],
            _RUN_COUNT: len(runs),
            _PAIR_COUNT: len(pairs),
        },
    )


def estimate_run_consistency(raw: Mapping[str, Any] | None = None) -> RunConsistency:
    """Resolve one judgment fixture, then average its canonical pairs."""
    experiment = _descriptor()
    resolved = resolve_run_consistency(experiment, {} if raw is None else raw)
    return evaluate_run_consistency(resolved)


def evaluate_run_consistency(resolved: Mapping[str, Any]) -> RunConsistency:
    """Score a fixture that has already passed validation."""
    task_id = str(resolved[_TASK])
    runs = tuple(str(item) for item in resolved[_RUNS])
    pairs = tuple(_resolved_pair(row) for row in resolved[_PAIRS])
    recorded = _recorded(runs, pairs)
    canonical = tuple(
        (runs[left], runs[right], recorded[(runs[left], runs[right])])
        for left in range(len(runs))
        for right in range(left + 1, len(runs))
    )
    numerator = sum(similarity for _left, _right, similarity in canonical)
    denominator = 0 if not canonical else _SCALE * len(canonical)
    consistency = None if not canonical else numerator / denominator
    evidence = consistency_evidence(
        task_id,
        runs,
        numerator,
        denominator,
        consistency,
        canonical,
    )
    return RunConsistency(
        task_id=task_id,
        run_ids=runs,
        run_count=len(runs),
        pair_count=len(canonical),
        canonical=canonical,
        numerator=numerator,
        denominator=denominator,
        consistency=consistency,
        evidence=evidence,
        outputs=_outputs(len(runs), numerator, denominator, consistency, canonical),
    )


def consistency_evidence(
    task_id: str,
    runs: tuple[str, ...],
    numerator: int,
    denominator: int,
    consistency: float | None,
    canonical: tuple[tuple[str, str, int], ...],
) -> str:
    """Join the task, canonical pairs, and the group score."""
    shown = _INSUFFICIENT if consistency is None else str(consistency)
    body = ";".join(f"{left},{right}:{similarity}" for left, right, similarity in canonical)
    return f"{task_id}|{len(runs)}|{len(canonical)}|{numerator}|{denominator}|{shown}|{body}"


class _Missing:
    pass


_MISSING = _Missing()


def _runs(value: Any) -> tuple[str, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "run_ids is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "run_ids rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "run_ids requires a list")
    if len(value) > _RUN_MAX:
        raise ContractViolation("INVALID_PARAMETER", "run_ids exceeds its bound")
    parsed = tuple(_identifier(item, "run_id") for item in value)
    if len(parsed) != len(set(parsed)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate run id")
    return parsed


def _pairs(value: Any) -> tuple[tuple[str, str, int], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "pairs is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "pairs rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "pairs requires a list")
    if len(value) > _PAIR_MAX:
        raise ContractViolation("INVALID_PARAMETER", "pairs exceeds its bound")
    return tuple(_pair(item) for item in value)


def _pair(value: Any) -> tuple[str, str, int]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "pairs contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"pairs.{missing} is required")
        return _fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "pairs rows require three fields")
    return _fields(
        {"run_a_id": value[0], "run_b_id": value[1], "similarity_bps": value[2]},
        allow_token=True,
    )


def _fields(value: Mapping[str, Any], allow_token: bool) -> tuple[str, str, int]:
    return (
        _identifier(value["run_a_id"], "run_a_id"),
        _identifier(value["run_b_id"], "run_b_id"),
        _similarity(value["similarity_bps"], allow_token),
    )


def _row_text(row: tuple[str, str, int]) -> list[str]:
    left, right, similarity = row
    return [left, right, str(similarity)]


def _resolved_pair(row: Sequence[Any]) -> tuple[str, str, int]:
    return _fields(
        {"run_a_id": row[0], "run_b_id": row[1], "similarity_bps": row[2]},
        allow_token=True,
    )


def _complete(runs: tuple[str, ...], pairs: tuple[tuple[str, str, int], ...]) -> None:
    if len(runs) < 2:
        if pairs:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "pairs must be empty when fewer than two runs",
            )
        return
    _recorded(runs, pairs)


def _recorded(runs: tuple[str, ...], pairs: tuple[tuple[str, str, int], ...]) -> dict[tuple[str, str], int]:
    index = {run_id: position for position, run_id in enumerate(runs)}
    recorded: dict[tuple[str, str], int] = {}
    for left, right, similarity in pairs:
        if left == right:
            raise ContractViolation("INVALID_PARAMETER", "identical run endpoints")
        if left not in index or right not in index:
            raise ContractViolation("INVALID_PARAMETER", "unknown run id")
        key = (left, right) if index[left] < index[right] else (right, left)
        if key in recorded:
            raise ContractViolation("INVALID_PARAMETER", "duplicate unordered pair")
        recorded[key] = similarity
    for earlier in range(len(runs)):
        for later in range(earlier + 1, len(runs)):
            if (runs[earlier], runs[later]) not in recorded:
                raise ContractViolation("INVALID_PARAMETER", "missing pair")
    return recorded


def _similarity(value: Any, allow_token: bool) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "similarity_bps rejects explicit null")
    if type(value) is int:
        number = value
    elif allow_token and _canonical(value) is not None:
        number = int(value)
    else:
        raise ContractViolation("INVALID_PARAMETER", "similarity_bps requires an int")
    if number < 0 or number > _SIMILARITY_MAX:
        raise ContractViolation("INVALID_PARAMETER", "similarity_bps is outside the declared range")
    return number


def _canonical(value: Any) -> int | None:
    if type(value) is not str or value == "" or not value.isdigit() or str(int(value)) != value:
        return None
    return int(value)


def _identifier(value: Any, name: str) -> str:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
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


def _outputs(
    run_count: int,
    numerator: int,
    denominator: int,
    consistency: float | None,
    canonical: tuple[tuple[str, str, int], ...],
) -> tuple[OutputValue, ...]:
    if consistency is None:
        score = ScalarValue(state="unavailable", reason_code=_INSUFFICIENT, unit="ratio")
    else:
        score = ScalarValue(state="finite", value=consistency, unit="ratio")
    rows = tuple(
        (ScalarValue(state="finite", value=similarity, unit="bps"),)
        for _left, _right, similarity in canonical
    )
    return (
        OutputValue(
            output_id="run_count",
            scalar=ScalarValue(state="finite", value=run_count, unit="count"),
        ),
        OutputValue(
            output_id="pair_count",
            scalar=ScalarValue(state="finite", value=len(canonical), unit="count"),
        ),
        OutputValue(
            output_id="numerator",
            scalar=ScalarValue(state="finite", value=numerator, unit="bps"),
        ),
        OutputValue(
            output_id="denominator",
            scalar=ScalarValue(state="finite", value=denominator, unit="bps"),
        ),
        OutputValue(
            output_id="consistency",
            table=TablePayload(
                column_ids=("consistency",),
                columns=(
                    ColumnSpec(column_id="consistency", value_type="tagged_scalar", unit="ratio"),
                ),
                rows=((score,),),
                total_count=1,
                truncated=False,
                row_limit=1,
            ),
        ),
        OutputValue(
            output_id="similarities",
            table=TablePayload(
                column_ids=("similarity_bps",),
                columns=(ColumnSpec(column_id="similarity_bps", value_type="int", unit="bps"),),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_PAIR_MAX,
            ),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CONSISTENCY_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged run consistency descriptor is missing")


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
