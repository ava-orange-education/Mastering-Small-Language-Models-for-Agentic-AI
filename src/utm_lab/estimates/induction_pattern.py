"""Induction-style pattern completion on one supplied token sequence.

The query is the last token. Earlier copies record the next token. Recency
uses the latest match position. Frequency uses support, then that same
position. Figure 3.7 is qualitative context. No storage grows with the
largest token id.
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
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import INDUCTION_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_LENGTH = 16
_MAX_TOKEN_ID = 32
_MAX_WORK = 20
_SERIALIZED_CELL_BYTES = 100
_SERIALIZED_OVERHEAD_BYTES = 2_000
_MAX_SERIALIZED_BYTES = 7_000
_LABEL = "deterministic induction pattern completion"
_NO_MATCH = "no_match"
_DERIVED_KEYS = ("length",)
_RECORDED_ASSUMPTIONS = (
    "The algorithm is a supplementary symbolic baseline for observable pattern completion.",
    "Interpretation is limited to the supplied sequence and the two selection rules.",
    "Figure 3.7 is qualitative context. Chapter 3 section 6, pages 76-77, is the source.",
    "Query is the last token. Match j satisfies 0 <= j < n-1 and tokens[j] == query.",
    "Each match records j, successor position j+1, and successor token tokens[j+1].",
    "Overlapping matches stay, including a match at the penultimate position.",
    "Candidates keep first-occurrence order. Support counts successor ids.",
    "Latest position is the greatest match index for that successor, not the successor index.",
    "Recency selects the greatest latest match position.",
    "Frequency selects the greatest support, then the greatest latest match position.",
    "No match is a successful result. Selected ids are absent, reason no_match, with no numeric value.",
    (
        "Bounds: length 1 through 16; token ids 0 through 32; work 2*(n-1) at most 20; "
        "worst-case serialized bytes are (6*(n-1)+5)*100+2000, at most 7000."
    ),
)


class InductionPatternResult(BaseModel):
    """Match evidence, first-seen candidates, and both selection rules."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tokens: tuple[int, ...]
    query: StrictInt
    evidence: tuple[tuple[int, int, int], ...]
    candidates: tuple[tuple[int, int, int], ...]
    recency_id: int | None
    frequency_id: int | None
    status: StrictStr
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_induction_pattern(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one sequence before scanning it for earlier copies."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if "tokens" in supplied:
        _tokens(supplied["tokens"])
    resolved = _checked(experiment, supplied)
    tokens = _tokens(resolved["tokens"])
    _structure(tokens)
    _bounds(len(tokens), max(tokens))
    if claimed["length"] is not None and claimed["length"] != len(tokens):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "length does not match the supplied tokens",
        )
    resolved["length"] = len(tokens)
    return _checked(experiment, resolved)


def estimate_induction_pattern(
    raw: Mapping[str, Any] | None = None,
) -> InductionPatternResult:
    """Validate the sequence, then apply recency and frequency."""
    experiment = _descriptor()
    resolved = resolve_induction_pattern(experiment, {} if raw is None else raw)
    tokens = _tokens(resolved["tokens"])
    evidence, candidates, recency_id, frequency_id = _complete(tokens)
    status = "matched" if evidence else _NO_MATCH
    return InductionPatternResult(
        tokens=tokens,
        query=tokens[-1],
        evidence=evidence,
        candidates=candidates,
        recency_id=recency_id,
        frequency_id=frequency_id,
        status=status,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(tokens, evidence, candidates, recency_id, frequency_id),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == INDUCTION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged induction pattern descriptor is missing")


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


def _tokens(value: object) -> tuple[int, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "tokens rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "tokens requires a list")
    items: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "tokens must be strict integers")
        items.append(item)
    return tuple(items)


def _structure(tokens: Sequence[int]) -> None:
    if len(tokens) < 1:
        raise ContractViolation("INVALID_PARAMETER", "sequence must be nonempty")
    if any(token < 0 for token in tokens):
        raise ContractViolation("INVALID_PARAMETER", "token id must be nonnegative")


def _bounds(length: int, largest_token: int) -> None:
    if length > _MAX_LENGTH:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "sequence length exceeds the declared bound",
        )
    if largest_token > _MAX_TOKEN_ID:
        raise ContractViolation("INVALID_PARAMETER", "token id exceeds the declared bound")
    if _work(length) > _MAX_WORK:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "pattern completion work exceeds the declared bound",
        )
    if _serialized_bytes(length) > _MAX_SERIALIZED_BYTES:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized pattern completion exceeds the declared bound",
        )


def _work(length: int) -> int:
    return 2 * (length - 1)


def _serialized_bytes(length: int) -> int:
    elements = 6 * (length - 1) + 5
    return elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES


def _complete(
    tokens: Sequence[int],
) -> tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int, int], ...], int | None, int | None]:
    query = tokens[-1]
    evidence: list[tuple[int, int, int]] = []
    support: dict[int, int] = {}
    latest: dict[int, int] = {}
    order: list[int] = []
    for index in range(len(tokens) - 1):
        if tokens[index] != query:
            continue
        successor = tokens[index + 1]
        evidence.append((index, index + 1, successor))
        if successor not in support:
            order.append(successor)
            support[successor] = 0
        support[successor] += 1
        latest[successor] = index
    candidates = tuple((token, support[token], latest[token]) for token in order)
    if not candidates:
        return tuple(evidence), candidates, None, None
    recency_id = max(order, key=lambda token: latest[token])
    frequency_id = max(order, key=lambda token: (support[token], latest[token]))
    return tuple(evidence), candidates, recency_id, frequency_id


def _outputs(
    tokens: Sequence[int],
    evidence: Sequence[tuple[int, int, int]],
    candidates: Sequence[tuple[int, int, int]],
    recency_id: int | None,
    frequency_id: int | None,
) -> tuple[OutputValue, ...]:
    evidence_rows = tuple(
        (
            ScalarValue(state="finite", value=match, unit="index"),
            ScalarValue(state="finite", value=successor_position, unit="index"),
            ScalarValue(state="finite", value=successor, unit="token"),
        )
        for match, successor_position, successor in evidence
    )
    candidate_rows = tuple(
        (
            ScalarValue(state="finite", value=token, unit="token"),
            ScalarValue(state="finite", value=count, unit="count"),
            ScalarValue(state="finite", value=latest, unit="index"),
        )
        for token, count, latest in candidates
    )
    matched = bool(evidence)
    return (
        _table(
            "match_evidence",
            ("match_position", "successor_position", "successor_id"),
            ("int", "int", "int"),
            evidence_rows,
        ),
        _table(
            "candidates",
            ("successor_id", "support_count", "latest_match_position"),
            ("int", "int", "int"),
            candidate_rows,
        ),
        _table(
            "selection",
            ("recency_id", "frequency_id"),
            ("tagged_scalar", "tagged_scalar"),
            ((_selection(recency_id), _selection(frequency_id)),),
        ),
        _table(
            "status",
            ("status",),
            ("tagged_scalar",),
            ((_status(len(evidence) if matched else None),),),
        ),
        _count("query", tokens[-1]),
        _count("length", len(tokens)),
    )


def _selection(value: int | None) -> ScalarValue:
    if value is None:
        return ScalarValue(state="unavailable", reason_code=_NO_MATCH, unit="token")
    return ScalarValue(state="finite", value=value, unit="token")


def _status(match_count: int | None) -> ScalarValue:
    if match_count is None:
        return ScalarValue(state="unavailable", reason_code=_NO_MATCH, unit="count")
    return ScalarValue(state="finite", value=match_count, unit="count")


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
