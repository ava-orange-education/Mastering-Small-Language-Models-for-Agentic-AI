"""Compute binary ranking metrics for one synthetic retrieval fixture.

C17-M02, p. 406, and the solved exercise, p. 414, are the public references.
Input caps, the empty-relevance contract, and the shared MRR cutoff are
supplementary. Rankings and judgments are fixture inputs.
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
from utm_lab.contracts.units import RETRIEVAL_EXPERIMENT_ID

_CUTOFF = "k"
_QUERIES = "queries"
_COUNT = "query_count"
_ROW_KEYS = ("query_id", "retrieved_ids", "relevant_ids")
_QUERY_MAX = 8
_LIST_MAX = 16
_ID_MAX = 16
_K_MAX = 8
_ZERO_RELEVANT = "zero_relevant_items"
_NO_HIT = "no_relevant_hit"
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)


class RankingMetrics(BaseModel):
    """Per-query cutoff metrics and their shared reciprocal-rank mean."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cutoff: StrictInt
    query_count: StrictInt
    mean_reciprocal_rank: float
    query_ids: tuple[StrictStr, ...]
    retained: tuple[tuple[StrictStr, ...], ...]
    hits: tuple[StrictInt, ...]
    relevant_counts: tuple[StrictInt, ...]
    precision: tuple[float, ...]
    recall: tuple[float | None, ...]
    ranks: tuple[StrictInt | None, ...]
    reciprocal_rank: tuple[float, ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_ranking_metrics(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every query, including ids beyond the cutoff, before a lease."""
    unknown = set(supplied) - {_CUTOFF, _QUERIES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    cutoff = _cutoff(supplied.get(_CUTOFF, _MISSING))
    queries = _queries(supplied.get(_QUERIES, _MISSING))
    _declared_count(supplied, len(queries))
    return _checked(
        experiment,
        {
            _CUTOFF: cutoff,
            _QUERIES: [_row_text(row) for row in queries],
            _COUNT: len(queries),
        },
    )


def estimate_ranking_metrics(raw: Mapping[str, Any] | None = None) -> RankingMetrics:
    """Resolve one fixture, then score it at the shared cutoff."""
    experiment = _descriptor()
    resolved = resolve_ranking_metrics(experiment, {} if raw is None else raw)
    return evaluate_ranking_metrics(resolved)


def evaluate_ranking_metrics(resolved: Mapping[str, Any]) -> RankingMetrics:
    """Score rankings that have already passed validation."""
    cutoff = int(resolved[_CUTOFF])
    parsed = tuple(_resolved_query(row) for row in resolved[_QUERIES])
    scored = tuple(_score(query, cutoff) for query in parsed)
    mean = sum(row[7] for row in scored) / len(scored)
    evidence = ranking_evidence(cutoff, mean, scored)
    return RankingMetrics(
        cutoff=cutoff,
        query_count=len(scored),
        mean_reciprocal_rank=mean,
        query_ids=tuple(row[0] for row in scored),
        retained=tuple(row[1] for row in scored),
        hits=tuple(row[2] for row in scored),
        relevant_counts=tuple(row[3] for row in scored),
        precision=tuple(row[4] for row in scored),
        recall=tuple(row[5] for row in scored),
        ranks=tuple(row[6] for row in scored),
        reciprocal_rank=tuple(row[7] for row in scored),
        evidence=evidence,
        outputs=_outputs(cutoff, mean, scored),
    )


def ranking_evidence(
    cutoff: int,
    mean: float,
    scored: tuple[tuple[Any, ...], ...],
) -> str:
    """Join each query's retained ids with the shared reciprocal-rank mean."""
    body = ";".join(
        ":".join(
            (
                query_id,
                ",".join(retained),
                str(hits),
                str(relevant_count),
                str(precision),
                _ZERO_RELEVANT if recall is None else str(recall),
                "" if rank is None else str(rank),
                str(reciprocal),
            )
        )
        for query_id, retained, hits, relevant_count, precision, recall, rank, reciprocal in scored
    )
    return f"{cutoff}|{len(scored)}|{mean}|{body}"


class _Missing:
    pass


_MISSING = _Missing()


def _cutoff(value: Any) -> int:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "k is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "k rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "k requires an int")
    if value < 1 or value > _K_MAX:
        raise ContractViolation("INVALID_PARAMETER", "k is outside the declared range")
    return value


def _queries(value: Any) -> tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "queries is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "queries rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "queries requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "queries requires a row")
    if len(value) > _QUERY_MAX:
        raise ContractViolation("INVALID_PARAMETER", "queries exceeds its bound")
    parsed = tuple(_query(item) for item in value)
    ids = [query_id for query_id, *_rest in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate query id")
    return parsed


def _query(value: Any) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "queries contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"queries.{missing} is required")
        return _fields(value, allow_token=False)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "queries rows require three fields")
    return _fields(
        {"query_id": value[0], "retrieved_ids": value[1], "relevant_ids": value[2]},
        allow_token=True,
    )


def _fields(value: Mapping[str, Any], allow_token: bool) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    return (
        _identifier(value["query_id"], "query_id"),
        _id_list(value["retrieved_ids"], "retrieved_ids", allow_token, duplicates=True),
        _id_list(value["relevant_ids"], "relevant_ids", allow_token, duplicates=False),
    )


def _row_text(row: tuple[str, tuple[str, ...], tuple[str, ...]]) -> list[str]:
    query_id, retrieved, relevant = row
    return [query_id, ",".join(retrieved), ",".join(relevant)]


def _resolved_query(row: Sequence[Any]) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    return _fields(
        {"query_id": row[0], "retrieved_ids": row[1], "relevant_ids": row[2]},
        allow_token=True,
    )


def _id_list(value: Any, name: str, allow_token: bool, duplicates: bool) -> tuple[str, ...]:
    if allow_token and type(value) is str:
        items: Sequence[Any] = () if value == "" else value.split(",")
    else:
        if value is None:
            raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ContractViolation("INVALID_PARAMETER", f"{name} requires a list")
        items = value
    if len(items) > _LIST_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} exceeds its bound")
    parsed = tuple(_identifier(item, name) for item in items)
    if not duplicates and len(parsed) != len(set(parsed)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate relevant id")
    return parsed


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


def _score(
    query: tuple[str, tuple[str, ...], tuple[str, ...]],
    cutoff: int,
) -> tuple[str, tuple[str, ...], int, int, float, float | None, int | None, float]:
    query_id, retrieved, relevant = query
    seen: set[str] = set()
    distinct: list[str] = []
    for item in retrieved:
        if item in seen:
            continue
        seen.add(item)
        distinct.append(item)
    retained = tuple(distinct[:cutoff])
    judgments = set(relevant)
    hits = sum(1 for item in retained if item in judgments)
    precision = hits / cutoff
    recall = None if not relevant else hits / len(relevant)
    rank: int | None = None
    reciprocal = 0.0
    for index, item in enumerate(retained, start=1):
        if item in judgments:
            rank = index
            reciprocal = 1 / index
            break
    return (query_id, retained, hits, len(relevant), precision, recall, rank, reciprocal)


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "query_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "query_count requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", "query_count does not match the supplied queries")


def _outputs(
    cutoff: int,
    mean: float,
    scored: tuple[tuple[Any, ...], ...],
) -> tuple[OutputValue, ...]:
    rows = tuple(_query_row(row) for row in scored)
    return (
        OutputValue(
            output_id="cutoff",
            scalar=ScalarValue(state="finite", value=cutoff, unit="count"),
        ),
        OutputValue(
            output_id="query_count",
            scalar=ScalarValue(state="finite", value=len(scored), unit="count"),
        ),
        OutputValue(
            output_id="mean_reciprocal_rank",
            scalar=ScalarValue(state="finite", value=mean, unit="ratio"),
        ),
        OutputValue(
            output_id="queries",
            table=TablePayload(
                column_ids=("hits", "relevant_count", "precision", "recall", "rank", "reciprocal_rank"),
                columns=(
                    ColumnSpec(column_id="hits", value_type="int", unit="count"),
                    ColumnSpec(column_id="relevant_count", value_type="int", unit="count"),
                    ColumnSpec(column_id="precision", value_type="finite_float", unit="ratio"),
                    ColumnSpec(column_id="recall", value_type="tagged_scalar", unit="ratio"),
                    ColumnSpec(column_id="rank", value_type="tagged_scalar", unit="count"),
                    ColumnSpec(column_id="reciprocal_rank", value_type="finite_float", unit="ratio"),
                ),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_QUERY_MAX,
            ),
        ),
    )


def _query_row(
    row: tuple[Any, ...],
) -> tuple[ScalarValue, ScalarValue, ScalarValue, ScalarValue, ScalarValue, ScalarValue]:
    _query_id, _retained, hits, relevant_count, precision, recall, rank, reciprocal = row
    if recall is None:
        recall_cell = ScalarValue(state="unavailable", reason_code=_ZERO_RELEVANT, unit="ratio")
    else:
        recall_cell = ScalarValue(state="finite", value=recall, unit="ratio")
    if rank is None:
        rank_cell = ScalarValue(state="unavailable", reason_code=_NO_HIT, unit="count")
    else:
        rank_cell = ScalarValue(state="finite", value=rank, unit="count")
    return (
        ScalarValue(state="finite", value=hits, unit="count"),
        ScalarValue(state="finite", value=relevant_count, unit="count"),
        ScalarValue(state="finite", value=precision, unit="ratio"),
        recall_cell,
        rank_cell,
        ScalarValue(state="finite", value=reciprocal, unit="ratio"),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == RETRIEVAL_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged retrieval ranking descriptor is missing")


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
