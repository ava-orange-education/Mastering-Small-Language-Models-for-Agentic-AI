"""Reciprocal rank fusion over caller-supplied rankings.

C11-M03, p. 260, C11-A07, and Code 11.2.py, p. 262, are the public references.
Strict bounds, exact rational accumulation, and per-list contribution evidence
are supplementary.
"""

from collections.abc import Mapping, Sequence
from fractions import Fraction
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
from utm_lab.contracts.units import FUSION_EXPERIMENT_ID

_MAX_LISTS = 4
_MAX_LENGTH = 4
_MAX_PLACEMENTS = 8
_MAX_UNIQUE = 6
_MAX_ID = 8
_MAX_K = 64
_MAX_RATIONAL = 410
_MAX_SERIAL = 20
_TABLE_ROW_LIMIT = 16
_SUPPLIED_KEYS = ("ranked_lists", "k")


class Contribution(BaseModel):
    """One source placement: zero-based list index and one-based rank."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    list_index: StrictInt
    rank: StrictInt


class FusedDocument(BaseModel):
    """One fused row after exact rational ordering."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: StrictInt
    canonical_id: StrictStr
    score: StrictFloat
    contributions: tuple[Contribution, ...]


class FusionResult(BaseModel):
    """Stable fused ranking and the original contribution evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ranked_lists: tuple[tuple[str, ...], ...]
    k: StrictInt
    rows: tuple[FusedDocument, ...]
    list_count: StrictInt
    placement_count: StrictInt
    unique_id_count: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_reciprocal_rank_fusion(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every list and the rational bounds before fusion."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    ranked_lists = _ranked_lists(supplied)
    damping = _damping(supplied)
    _resource_bounds(ranked_lists, damping)
    return _checked(experiment, {"ranked_lists": ranked_lists, "k": damping})


def estimate_reciprocal_rank_fusion(
    raw: Mapping[str, Any] | None = None,
) -> FusionResult:
    """Resolve one request, then fuse its rankings."""
    experiment = _descriptor()
    resolved = resolve_reciprocal_rank_fusion(experiment, {} if raw is None else raw)
    rows = fuse_rankings(resolved["ranked_lists"], resolved["k"])
    return _assemble(resolved, rows)


def fuse_rankings(
    ranked_lists: Sequence[Sequence[str]],
    damping: int,
) -> tuple[FusedDocument, ...]:
    """Order IDs by descending exact score, then ascending canonical ID."""
    scores, contributions = _accumulate(ranked_lists, damping)
    ordered = sorted(scores, key=lambda identifier: (-scores[identifier], identifier))
    return tuple(
        FusedDocument(
            rank=index,
            canonical_id=identifier,
            score=float(scores[identifier]),
            contributions=contributions[identifier],
        )
        for index, identifier in enumerate(ordered, start=1)
    )


def _accumulate(
    ranked_lists: Sequence[Sequence[str]],
    damping: int,
) -> tuple[dict[str, Fraction], dict[str, tuple[Contribution, ...]]]:
    scores: dict[str, Fraction] = {}
    contributions: dict[str, list[Contribution]] = {}
    for list_index, items in enumerate(ranked_lists):
        for rank, identifier in enumerate(items, start=1):
            scores[identifier] = scores.get(identifier, Fraction(0)) + Fraction(1, damping + rank)
            contributions.setdefault(identifier, []).append(
                Contribution(list_index=list_index, rank=rank)
            )
    return scores, {identifier: tuple(items) for identifier, items in contributions.items()}


def _assemble(resolved: Mapping[str, Any], rows: tuple[FusedDocument, ...]) -> FusionResult:
    ranked_lists = tuple(tuple(items) for items in resolved["ranked_lists"])
    damping = resolved["k"]
    placements = sum(len(items) for items in ranked_lists)
    unique = len({identifier for items in ranked_lists for identifier in items})
    if len(rows) != unique or any(row.rank != index for index, row in enumerate(rows, start=1)):
        raise ContractViolation("OUTPUT_CONTRACT", "fusion disagreed with the derived ranking")
    return FusionResult(
        ranked_lists=ranked_lists,
        k=damping,
        rows=rows,
        list_count=len(ranked_lists),
        placement_count=placements,
        unique_id_count=unique,
        outputs=_outputs(rows, len(ranked_lists), placements, unique),
    )


def _resource_bounds(ranked_lists: tuple[tuple[str, ...], ...], damping: int) -> None:
    placements = sum(len(items) for items in ranked_lists)
    identifiers = {identifier for items in ranked_lists for identifier in items}
    if len(ranked_lists) > _MAX_LISTS:
        raise ContractViolation("INVALID_PARAMETER", "list count exceeds the declared bound")
    if placements > _MAX_PLACEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "placement count exceeds the declared bound")
    if len(identifiers) > _MAX_UNIQUE:
        raise ContractViolation("INVALID_PARAMETER", "unique id count exceeds the declared bound")
    rational = _rational_work(ranked_lists, damping, len(identifiers))
    if rational > _MAX_RATIONAL:
        raise ContractViolation("INVALID_PARAMETER", "rational work exceeds the declared bound")
    serial = len(identifiers) + placements + sum(len(identifier) for identifier in identifiers)
    if serial > _MAX_SERIAL:
        raise ContractViolation("INVALID_PARAMETER", "serialized fusion output exceeds the declared bound")


def _rational_work(
    ranked_lists: tuple[tuple[str, ...], ...],
    damping: int,
    unique: int,
) -> int:
    operand = 0
    for items in ranked_lists:
        for rank, _identifier in enumerate(items, start=1):
            operand += damping + rank
    return operand + unique


def _ranked_lists(supplied: Mapping[str, Any]) -> tuple[tuple[str, ...], ...]:
    if "ranked_lists" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "ranked_lists is required")
    value = supplied["ranked_lists"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "ranked_lists rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "ranked lists require a list")
    lists: list[tuple[str, ...]] = []
    for row in value:
        lists.append(_one_list(row))
    return tuple(lists)


def _one_list(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "ranked list requires a list")
    if len(value) > _MAX_LENGTH:
        raise ContractViolation("INVALID_PARAMETER", "list length exceeds the declared bound")
    items: list[str] = []
    seen: set[str] = set()
    for item in value:
        if type(item) is not str:
            raise ContractViolation("INVALID_PARAMETER", "canonical id requires a string")
        if item == "":
            raise ContractViolation("INVALID_PARAMETER", "canonical id must be nonempty")
        if len(item) > _MAX_ID:
            raise ContractViolation("INVALID_PARAMETER", "canonical id exceeds the declared bound")
        if item in seen:
            raise ContractViolation("INVALID_PARAMETER", "duplicate id within a list")
        seen.add(item)
        items.append(item)
    return tuple(items)


def _damping(supplied: Mapping[str, Any]) -> int:
    if "k" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "k is required")
    value = supplied["k"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "k rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "k requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", "k must be nonnegative")
    if value > _MAX_K:
        raise ContractViolation("INVALID_PARAMETER", "k exceeds the declared bound")
    return value


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == FUSION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged reciprocal rank fusion descriptor is missing")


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


def _outputs(
    rows: tuple[FusedDocument, ...],
    list_count: int,
    placements: int,
    unique: int,
) -> tuple[OutputValue, ...]:
    return (
        _ranking_table(rows),
        _contribution_table(rows),
        _count("list_count", list_count),
        _count("placement_count", placements),
        _count("unique_id_count", unique),
    )


def _ranking_table(rows: tuple[FusedDocument, ...]) -> OutputValue:
    table_rows = tuple(
        (
            ScalarValue(state="finite", value=row.rank, unit="count"),
            ScalarValue(state="unavailable", reason_code=row.canonical_id, unit="id"),
            ScalarValue(state="finite", value=row.score, unit="1"),
        )
        for row in rows
    )
    return _table(
        "ranking",
        ("rank", "canonical_id", "score"),
        ("int", "tagged_scalar", "finite_float"),
        table_rows,
    )


def _contribution_table(rows: tuple[FusedDocument, ...]) -> OutputValue:
    table_rows = tuple(
        (
            ScalarValue(state="finite", value=row.rank, unit="count"),
            ScalarValue(state="unavailable", reason_code=row.canonical_id, unit="id"),
            ScalarValue(state="finite", value=contribution.list_index, unit="index"),
            ScalarValue(state="finite", value=contribution.rank, unit="count"),
        )
        for row in rows
        for contribution in row.contributions
    )
    return _table(
        "contributions",
        ("rank", "canonical_id", "list_index", "source_rank"),
        ("int", "tagged_scalar", "int", "int"),
        table_rows,
    )


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    value_types: tuple[str, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=column_ids,
            columns=tuple(
                ColumnSpec(column_id=column_id, value_type=value_type, unit=None)  # type: ignore[arg-type]
                for column_id, value_type in zip(column_ids, value_types, strict=True)
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
