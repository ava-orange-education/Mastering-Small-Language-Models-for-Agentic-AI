"""Checkpoint partial credit and an exact-match proxy.

Both rules score the same supplied outcomes. Counting is exact and integer.
Fractions are formed only after the numerators and denominators. Adjacent
changes keep their sign. Figure 3.6 is qualitative context.
"""

import math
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
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import CHECKPOINT_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_CHECKPOINTS = 4
_MAX_ITEMS = 4
_MAX_STEP = 64
_MAX_SUBSTEPS = 8
_MAX_WORK = 40
_SERIALIZED_CELL_BYTES = 100
_SERIALIZED_OVERHEAD_BYTES = 2_000
_MAX_SERIALIZED_BYTES = 7_000
_LABEL = "deterministic checkpoint scoring comparison"
_DERIVED_KEYS = ("checkpoint_count", "item_count")
_RECORDED_ASSUMPTIONS = (
    "The synthetic outcomes and both scoring rules are a supplementary illustration of measurement dependence.",
    "Figure 3.6 is qualitative context. Item columns stay aligned across checkpoints.",
    "Partial credit is sum(counts) / (N * S). All-substeps-correct is a synthetic exact-match proxy: count(counts == S) / N.",
    "Adjacent change is the later fraction minus the earlier fraction. Decreases, ties, and increases are retained.",
    "Counts are exact integers before conversion to finite fractions. Arithmetic after that conversion is IEEE-754 binary64.",
    (
        "Bounds: 2 through 4 checkpoints; 1 through 4 items; steps 0 through 64; "
        "S is 1 through 8; work C*(2*N+2)+2*(C-1) at most 40; serialized bytes are "
        "output elements * 100 + 2000, at most 7000."
    ),
)


class CheckpointInterval(BaseModel):
    """One signed change between adjacent checkpoints."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start_step: StrictInt
    end_step: StrictInt
    partial_change: float
    all_correct_change: float


class CheckpointScoringResult(BaseModel):
    """Integer counts and both finite scoring rules."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    steps: tuple[int, ...]
    counts: tuple[tuple[int, ...], ...]
    partial_numerators: tuple[int, ...]
    partial_denominator: StrictInt
    all_numerators: tuple[int, ...]
    all_denominator: StrictInt
    partial_fractions: tuple[float, ...]
    all_fractions: tuple[float, ...]
    intervals: tuple[CheckpointInterval, ...]
    substeps: StrictInt
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_checkpoint_scoring(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one scoring request before counting any checkpoint."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if "steps" in supplied:
        _steps(supplied["steps"])
    if "substeps" in supplied:
        _substeps(supplied["substeps"])
    if "correct_substeps" in supplied:
        _counts(supplied["correct_substeps"])
    resolved = _checked(experiment, supplied)
    steps = _steps(resolved["steps"])
    substeps = _substeps(resolved["substeps"])
    counts = _counts(resolved["correct_substeps"])
    _structure(steps, substeps, counts)
    checkpoint_count = len(steps)
    item_count = len(counts[0])
    if claimed["checkpoint_count"] is not None and claimed["checkpoint_count"] != checkpoint_count:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "checkpoint_count does not match the supplied steps",
        )
    if claimed["item_count"] is not None and claimed["item_count"] != item_count:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "item_count does not match the supplied counts",
        )
    _bounds(steps, substeps, item_count)
    resolved["checkpoint_count"] = checkpoint_count
    resolved["item_count"] = item_count
    return _checked(experiment, resolved)


def estimate_checkpoint_scoring(
    raw: Mapping[str, Any] | None = None,
) -> CheckpointScoringResult:
    """Validate raw or resolved inputs, then score every checkpoint."""
    experiment = _descriptor()
    resolved = resolve_checkpoint_scoring(experiment, {} if raw is None else raw)
    steps = _steps(resolved["steps"])
    substeps = _substeps(resolved["substeps"])
    counts = _counts(resolved["correct_substeps"])
    partial_numerators, all_numerators, partial_fractions, all_fractions, intervals = _score(
        steps,
        substeps,
        counts,
    )
    item_count = len(counts[0])
    return CheckpointScoringResult(
        steps=steps,
        counts=counts,
        partial_numerators=partial_numerators,
        partial_denominator=item_count * substeps,
        all_numerators=all_numerators,
        all_denominator=item_count,
        partial_fractions=partial_fractions,
        all_fractions=all_fractions,
        intervals=intervals,
        substeps=substeps,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            steps,
            counts,
            partial_numerators,
            item_count * substeps,
            all_numerators,
            item_count,
            partial_fractions,
            all_fractions,
            intervals,
            substeps,
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CHECKPOINT_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged checkpoint scoring descriptor is missing")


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


def _steps(value: object) -> tuple[int, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "steps rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "steps requires a list")
    items: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "steps must be strict integers")
        items.append(item)
    return tuple(items)


def _substeps(value: object) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "substeps rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "substeps requires an int")
    if value < 1:
        raise ContractViolation("INVALID_PARAMETER", "substeps must be positive")
    return value


def _counts(value: object) -> tuple[tuple[int, ...], ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "correct_substeps rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "correct_substeps requires a matrix")
    rows: list[tuple[int, ...]] = []
    width: int | None = None
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", "correct_substeps must be rectangular")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", "correct_substeps rejects a ragged matrix")
        checked: list[int] = []
        for item in row:
            if type(item) is not int:
                raise ContractViolation(
                    "INVALID_PARAMETER",
                    "counts must be strict integers",
                )
            checked.append(item)
        rows.append(tuple(checked))
    return tuple(rows)


def _structure(steps: Sequence[int], substeps: int, counts: Sequence[Sequence[int]]) -> None:
    if len(steps) < 2:
        raise ContractViolation("INVALID_PARAMETER", "at least two checkpoints are required")
    if any(step < 0 for step in steps):
        raise ContractViolation("INVALID_PARAMETER", "step must be nonnegative")
    if any(steps[index] <= steps[index - 1] for index in range(1, len(steps))):
        raise ContractViolation("INVALID_PARAMETER", "steps must be strictly increasing")
    if len(counts) != len(steps):
        raise ContractViolation("INVALID_PARAMETER", "checkpoint rows do not match the steps")
    if len(counts[0]) < 1:
        raise ContractViolation("INVALID_PARAMETER", "at least one item is required")
    for row in counts:
        for count in row:
            if count < 0 or count > substeps:
                raise ContractViolation("INVALID_PARAMETER", "count is outside the substep range")


def _bounds(steps: Sequence[int], substeps: int, item_count: int) -> None:
    checkpoint_count = len(steps)
    if checkpoint_count > _MAX_CHECKPOINTS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "checkpoint count exceeds the declared bound",
        )
    if item_count > _MAX_ITEMS:
        raise ContractViolation("INVALID_PARAMETER", "item count exceeds the declared bound")
    if any(step > _MAX_STEP for step in steps):
        raise ContractViolation("INVALID_PARAMETER", "step exceeds the declared bound")
    if substeps > _MAX_SUBSTEPS:
        raise ContractViolation("INVALID_PARAMETER", "substeps exceed the declared bound")
    work = checkpoint_count * (2 * item_count + 2) + 2 * (checkpoint_count - 1)
    output = checkpoint_count * item_count + 7 * checkpoint_count + 4 * (checkpoint_count - 1)
    serialized = output * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES
    if work > _MAX_WORK:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "checkpoint scoring work exceeds the declared bound",
        )
    if serialized > _MAX_SERIALIZED_BYTES:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized checkpoint scoring exceeds the declared bound",
        )


def _score(
    steps: Sequence[int],
    substeps: int,
    counts: Sequence[Sequence[int]],
) -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[CheckpointInterval, ...],
]:
    item_count = len(counts[0])
    partial_denominator = item_count * substeps
    partial_numerators = tuple(sum(row) for row in counts)
    all_numerators = tuple(sum(1 for count in row if count == substeps) for row in counts)
    partial_fractions = tuple(numerator / partial_denominator for numerator in partial_numerators)
    all_fractions = tuple(numerator / item_count for numerator in all_numerators)
    intervals = tuple(
        CheckpointInterval(
            start_step=steps[index],
            end_step=steps[index + 1],
            partial_change=partial_fractions[index + 1] - partial_fractions[index],
            all_correct_change=all_fractions[index + 1] - all_fractions[index],
        )
        for index in range(len(steps) - 1)
    )
    if any(not math.isfinite(value) for value in (*partial_fractions, *all_fractions)):
        raise ContractViolation("INVALID_PARAMETER", "checkpoint fractions are outside the supported domain")
    return partial_numerators, all_numerators, partial_fractions, all_fractions, intervals


def _outputs(
    steps: Sequence[int],
    counts: Sequence[Sequence[int]],
    partial_numerators: Sequence[int],
    partial_denominator: int,
    all_numerators: Sequence[int],
    all_denominator: int,
    partial_fractions: Sequence[float],
    all_fractions: Sequence[float],
    intervals: Sequence[CheckpointInterval],
    substeps: int,
) -> tuple[OutputValue, ...]:
    count_rows = tuple(
        (
            ScalarValue(state="finite", value=checkpoint_index, unit="index"),
            ScalarValue(state="finite", value=item_index, unit="index"),
            ScalarValue(state="finite", value=count, unit="count"),
        )
        for checkpoint_index, row in enumerate(counts)
        for item_index, count in enumerate(row)
    )
    score_rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=steps[index], unit="step"),
            ScalarValue(state="finite", value=partial_numerators[index], unit="count"),
            ScalarValue(state="finite", value=partial_denominator, unit="count"),
            ScalarValue(state="finite", value=all_numerators[index], unit="count"),
            ScalarValue(state="finite", value=all_denominator, unit="count"),
            ScalarValue(state="finite", value=partial_fractions[index], unit="fraction"),
            ScalarValue(state="finite", value=all_fractions[index], unit="fraction"),
        )
        for index in range(len(steps))
    )
    change_rows = tuple(
        (
            ScalarValue(state="finite", value=interval.start_step, unit="step"),
            ScalarValue(state="finite", value=interval.end_step, unit="step"),
            ScalarValue(state="finite", value=interval.partial_change, unit="fraction"),
            ScalarValue(state="finite", value=interval.all_correct_change, unit="fraction"),
        )
        for interval in intervals
    )
    return (
        _table(
            "correct_counts",
            ("checkpoint_index", "item_index", "count"),
            ("int", "int", "int"),
            count_rows,
        ),
        _table(
            "checkpoint_scores",
            (
                "checkpoint_index",
                "step",
                "partial_numerator",
                "partial_denominator",
                "all_numerator",
                "all_denominator",
                "partial_credit",
                "all_substeps_correct",
            ),
            ("int", "int", "int", "int", "int", "int", "finite_float", "finite_float"),
            score_rows,
        ),
        _table(
            "adjacent_changes",
            ("start_step", "end_step", "partial_change", "all_correct_change"),
            ("int", "int", "finite_float", "finite_float"),
            change_rows,
        ),
        _count("checkpoint_count", len(steps)),
        _count("item_count", all_denominator),
        _count("substeps", substeps),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
