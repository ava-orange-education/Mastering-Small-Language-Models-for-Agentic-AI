"""Exhaustive cosine top-k ranking over bounded synthetic vectors.

C11-M01, p. 255, and C11-M02, Chapter 11 section 2, are the public references.
Bounded synthetic vectors, the deterministic tie rule, and the top-k output
contract are supplementary.
"""

import math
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
from utm_lab.contracts.units import COSINE_EXPERIMENT_ID

_MAX_WIDTH = 4
_MAX_ABS = 8
_MAX_CANDIDATES = 6
_MAX_ID = 12
_MAX_K = 6
_MAX_ARITH = 64
_MAX_WORK = 16
_MAX_SERIAL = 48
_TABLE_ROW_LIMIT = 16
_SUPPLIED_KEYS = ("query", "candidate_ids", "candidate_vectors", "k")


class RankedCandidate(BaseModel):
    """One returned row: one-based rank, id, and binary64 cosine."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: StrictInt
    candidate_id: StrictStr
    cosine: StrictFloat


class CosineRankingResult(BaseModel):
    """Exhaustive scores and the stable top-k prefix."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: tuple[int, ...]
    candidate_ids: tuple[str, ...]
    candidate_vectors: tuple[tuple[int, ...], ...]
    k: StrictInt
    rows: tuple[RankedCandidate, ...]
    candidate_count: StrictInt
    scored_count: StrictInt
    returned_count: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_cosine_ranking(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every candidate and the derived bounds before cosine ranking."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    query = _query(supplied)
    candidates = _candidates(supplied, len(query))
    k = _k(supplied)
    _arithmetic_bounds(query, candidates)
    _resource_bounds(query, candidates, k)
    return _checked(
        experiment,
        {
            "query": query,
            "candidate_ids": tuple(candidate_id for candidate_id, _vector in candidates),
            "candidate_vectors": tuple(vector for _candidate_id, vector in candidates),
            "k": k,
        },
    )


def estimate_cosine_ranking(
    raw: Mapping[str, Any] | None = None,
) -> CosineRankingResult:
    """Resolve one request, then rank every candidate."""
    experiment = _descriptor()
    resolved = resolve_cosine_ranking(experiment, {} if raw is None else raw)
    rows = rank_candidates(
        resolved["query"],
        resolved["candidate_ids"],
        resolved["candidate_vectors"],
        resolved["k"],
    )
    return _assemble(resolved, rows)


def rank_candidates(
    query: Sequence[int],
    candidate_ids: Sequence[str],
    candidate_vectors: Sequence[Sequence[int]],
    k: int,
) -> tuple[RankedCandidate, ...]:
    """Score every candidate and return the stable top-k prefix."""
    scored = score_candidates(query, candidate_ids, candidate_vectors)
    ranked = sorted(scored, key=lambda item: -item[1])
    returned = ranked[: min(k, len(ranked))]
    return tuple(
        RankedCandidate(rank=index + 1, candidate_id=candidate_id, cosine=cosine)
        for index, (candidate_id, cosine) in enumerate(returned)
    )


def score_candidates(
    query: Sequence[int],
    candidate_ids: Sequence[str],
    candidate_vectors: Sequence[Sequence[int]],
) -> tuple[tuple[str, float], ...]:
    """Return declaration-order binary64 cosines. No rounding is applied."""
    scores: list[tuple[str, float]] = []
    for candidate_id, vector in zip(candidate_ids, candidate_vectors, strict=True):
        dot, query_square, candidate_square = _integers(query, vector)
        cosine = dot / (math.sqrt(query_square) * math.sqrt(candidate_square))
        scores.append((candidate_id, cosine))
    return tuple(scores)


def _assemble(
    resolved: Mapping[str, Any],
    rows: tuple[RankedCandidate, ...],
) -> CosineRankingResult:
    query = tuple(resolved["query"])
    candidate_ids = tuple(resolved["candidate_ids"])
    vectors = tuple(tuple(vector) for vector in resolved["candidate_vectors"])
    k = resolved["k"]
    count = len(candidate_ids)
    returned = min(k, count)
    if len(rows) != returned or any(row.rank != index + 1 for index, row in enumerate(rows)):
        raise ContractViolation("OUTPUT_CONTRACT", "ranking disagreed with the derived top-k size")
    return CosineRankingResult(
        query=query,
        candidate_ids=candidate_ids,
        candidate_vectors=vectors,
        k=k,
        rows=rows,
        candidate_count=count,
        scored_count=count,
        returned_count=returned,
        outputs=_outputs(rows, count, returned),
    )


def _arithmetic_bounds(
    query: tuple[int, ...],
    candidates: tuple[tuple[str, tuple[int, ...]], ...],
) -> None:
    query_square = _square(query)
    if query_square > _MAX_ARITH:
        raise ContractViolation("INVALID_PARAMETER", "arithmetic magnitude exceeds the declared bound")
    for _candidate_id, vector in candidates:
        dot, left_square, right_square = _integers(query, vector)
        if left_square > _MAX_ARITH or right_square > _MAX_ARITH or abs(dot) > _MAX_ARITH:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "arithmetic magnitude exceeds the declared bound",
            )


def _resource_bounds(
    query: tuple[int, ...],
    candidates: tuple[tuple[str, tuple[int, ...]], ...],
    k: int,
) -> None:
    count = len(candidates)
    if count * len(query) > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "exhaustive ranking work exceeds the declared bound")
    returned = min(k, count)
    serial = returned + sum(len(candidate_id) for candidate_id, _vector in candidates)
    if serial > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized ranking output exceeds the declared bound",
        )


def _query(supplied: Mapping[str, Any]) -> tuple[int, ...]:
    if "query" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "query is required")
    value = supplied["query"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "query rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "query requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "query vector must be nonempty")
    if len(value) > _MAX_WIDTH:
        raise ContractViolation("INVALID_PARAMETER", "vector width exceeds the declared bound")
    query = tuple(_component(item) for item in value)
    if _square(query) == 0:
        raise ContractViolation("INVALID_PARAMETER", "query vector must be nonzero")
    return query


def _candidates(
    supplied: Mapping[str, Any],
    width: int,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    ids = _candidate_ids(supplied)
    vectors = _candidate_vectors(supplied)
    if len(ids) != len(vectors):
        raise ContractViolation("INVALID_PARAMETER", "candidate ids and vectors must align")
    if len(ids) > _MAX_CANDIDATES:
        raise ContractViolation("INVALID_PARAMETER", "candidate count exceeds the declared bound")
    if len(set(ids)) != len(ids):
        raise ContractViolation("INVALID_PARAMETER", "candidate ids must be unique")
    rows: list[tuple[str, tuple[int, ...]]] = []
    for candidate_id, vector in zip(ids, vectors, strict=True):
        if len(vector) != width:
            raise ContractViolation("INVALID_PARAMETER", "candidate width must match the query")
        if _square(vector) == 0:
            raise ContractViolation("INVALID_PARAMETER", "candidate vector must be nonzero")
        rows.append((candidate_id, vector))
    return tuple(rows)


def _candidate_ids(supplied: Mapping[str, Any]) -> tuple[str, ...]:
    if "candidate_ids" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "candidate_ids is required")
    value = supplied["candidate_ids"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "candidate_ids rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "candidate ids require a list")
    items: list[str] = []
    for item in value:
        if type(item) is not str:
            raise ContractViolation("INVALID_PARAMETER", "candidate id requires a string")
        if item == "":
            raise ContractViolation("INVALID_PARAMETER", "candidate id must be nonempty")
        if len(item) > _MAX_ID:
            raise ContractViolation("INVALID_PARAMETER", "candidate id exceeds the declared bound")
        items.append(item)
    return tuple(items)


def _candidate_vectors(supplied: Mapping[str, Any]) -> tuple[tuple[int, ...], ...]:
    if "candidate_vectors" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "candidate_vectors is required")
    value = supplied["candidate_vectors"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "candidate_vectors rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "candidate vectors require a matrix")
    rows: list[tuple[int, ...]] = []
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", "candidate vector requires a list")
        rows.append(tuple(_component(item) for item in row))
    return tuple(rows)


def _component(value: object) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "component requires an int")
    if abs(value) > _MAX_ABS:
        raise ContractViolation("INVALID_PARAMETER", "component magnitude exceeds the declared bound")
    return value


def _k(supplied: Mapping[str, Any]) -> int:
    if "k" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "k is required")
    value = supplied["k"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "k rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "k requires an int")
    if value < 1:
        raise ContractViolation("INVALID_PARAMETER", "k must be positive")
    if value > _MAX_K:
        raise ContractViolation("INVALID_PARAMETER", "k exceeds the declared bound")
    return value


def _integers(query: Sequence[int], vector: Sequence[int]) -> tuple[int, int, int]:
    dot = 0
    for left, right in zip(query, vector, strict=True):
        dot += left * right
    return dot, _square(query), _square(vector)


def _square(vector: Sequence[int]) -> int:
    total = 0
    for component in vector:
        total += component * component
    return total


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == COSINE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged cosine ranking descriptor is missing")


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
    rows: tuple[RankedCandidate, ...],
    count: int,
    returned: int,
) -> tuple[OutputValue, ...]:
    return (
        _ranking_table(rows),
        _count("candidate_count", count),
        _count("scored_count", count),
        _count("returned_count", returned),
    )


def _ranking_table(rows: tuple[RankedCandidate, ...]) -> OutputValue:
    table_rows = tuple(
        (
            ScalarValue(state="finite", value=row.rank, unit="count"),
            ScalarValue(state="unavailable", reason_code=row.candidate_id, unit="id"),
            ScalarValue(state="finite", value=row.cosine, unit="1"),
        )
        for row in rows
    )
    return _table(
        "ranking",
        ("rank", "candidate_id", "cosine"),
        ("int", "tagged_scalar", "finite_float"),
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
