"""UTF-8 byte tokenizer diagnostic for a supplied list of strings.

Each byte is one token id in [0, 255]. There is no BOS or EOS token.
Ratios use Unicode code points, not grapheme clusters. A zero code-point
total leaves the weighted ratio unavailable.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import UTF8_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_TERMS = 6
_MAX_CODE_POINTS_PER_TERM = 8
_MAX_CODE_POINTS = 20
_MAX_BYTES_PER_TERM = 16
_MAX_BYTES = 24
_MAX_WORK = 30
_SERIALIZED_CELL_BYTES = 100
_SERIALIZED_OVERHEAD_BYTES = 2_000
_MAX_SERIALIZED_BYTES = 7_000
_LABEL = "deterministic utf-8 byte tokenizer diagnostic"
_ZERO_CODE_POINTS = "zero_code_point_denominator"
_DERIVED_KEYS = ("term_count",)
_RECORDED_ASSUMPTIONS = (
    "Each strict UTF-8 byte is one token id in [0, 255]. BOS and EOS are excluded.",
    "The corpus-weighted ratio and the strict round-trip check are supplementary.",
    "ratio = token_count / max(1, code_point_count). The denominator counts code points.",
    "Code points are not grapheme clusters. No normalization, stripping, or case folding is applied.",
    "weighted_ratio = sum(token_counts) / sum(code_point_counts).",
    "A zero code-point total is unavailable, reason zero_code_point_denominator, with no numeric value.",
    "warning = unweighted_mean > 0.50. Ratios describe the UTF-8 byte baseline.",
    "The round-trip decodes the complete byte sequence and requires exact string equality.",
    (
        "Bounds: 0 through 6 terms; 8 code points per term; 20 code points in total; "
        "16 bytes per term; 24 bytes in total; work is code points plus bytes, at most 30; "
        "serialized bytes are (bytes + code points + 4 * terms + 4) * 100 + 2000, at most 7000."
    ),
)


class Utf8TokenizerResult(BaseModel):
    """Per-term byte ids, ratios, and the two aggregate measurements."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    terms: tuple[str, ...]
    byte_ids: tuple[tuple[int, ...], ...]
    code_point_counts: tuple[int, ...]
    token_counts: tuple[int, ...]
    ratios: tuple[float, ...]
    round_trips: tuple[bool, ...]
    sequence_round_trip: StrictBool
    unweighted_mean: float
    weighted_ratio: float | None
    weighted_reason: StrictStr | None
    warning: StrictBool
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_utf8_byte_tokenizer(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve terms before encoding them or building the request digest."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if "terms" in supplied:
        _terms(supplied["terms"])
    resolved = _checked(experiment, supplied)
    terms = _terms(resolved["terms"])
    encoded = _measure(terms)
    _bounds(terms, encoded)
    if claimed["term_count"] is not None and claimed["term_count"] != len(terms):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "term_count does not match the supplied terms",
        )
    resolved["terms"] = terms
    resolved["term_count"] = len(terms)
    return _checked(experiment, resolved)


def estimate_utf8_byte_tokenizer(
    raw: Mapping[str, Any] | None = None,
) -> Utf8TokenizerResult:
    """Validate a term list, then measure the UTF-8 byte baseline."""
    experiment = _descriptor()
    resolved = resolve_utf8_byte_tokenizer(experiment, {} if raw is None else raw)
    terms = _terms(resolved["terms"])
    return _diagnose(experiment, terms)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == UTF8_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged UTF-8 tokenizer descriptor is missing")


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


def _terms(value: object) -> tuple[str, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "terms rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "terms requires a list")
    terms: list[str] = []
    for item in value:
        if type(item) is not str:
            raise ContractViolation("INVALID_PARAMETER", "terms must be strings")
        if _lone_surrogate(item):
            raise ContractViolation("INVALID_PARAMETER", "lone surrogate")
        terms.append(item)
    return tuple(terms)


def _lone_surrogate(term: str) -> bool:
    return any(0xD800 <= ord(character) <= 0xDFFF for character in term)


def _measure(terms: Sequence[str]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(term.encode("utf-8")) for term in terms)


def _bounds(terms: Sequence[str], encoded: Sequence[Sequence[int]]) -> None:
    if len(terms) > _MAX_TERMS:
        raise ContractViolation("INVALID_PARAMETER", "term count exceeds the declared bound")
    points = [len(term) for term in terms]
    if any(count > _MAX_CODE_POINTS_PER_TERM for count in points):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "code points per term exceed the declared bound",
        )
    if sum(points) > _MAX_CODE_POINTS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "code point count exceeds the declared bound",
        )
    widths = [len(row) for row in encoded]
    if any(count > _MAX_BYTES_PER_TERM for count in widths):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "bytes per term exceed the declared bound",
        )
    if sum(widths) > _MAX_BYTES:
        raise ContractViolation("INVALID_PARAMETER", "byte count exceeds the declared bound")
    if _work(sum(points), sum(widths)) > _MAX_WORK:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "tokenizer work exceeds the declared bound",
        )
    if _serialized_bytes(len(terms), sum(points), sum(widths)) > _MAX_SERIALIZED_BYTES:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized tokenizer diagnostic exceeds the declared bound",
        )


def _work(code_points: int, byte_count: int) -> int:
    return code_points + byte_count


def _serialized_bytes(term_count: int, code_points: int, byte_count: int) -> int:
    elements = byte_count + code_points + 4 * term_count + 4
    return elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES


def _diagnose(experiment: ExperimentDescriptor, terms: Sequence[str]) -> Utf8TokenizerResult:
    encoded = _measure(terms)
    points = tuple(len(term) for term in terms)
    tokens = tuple(len(row) for row in encoded)
    ratios = tuple(count / max(1, point) for count, point in zip(tokens, points, strict=True))
    round_trips = tuple(
        bytes(row).decode("utf-8") == term for term, row in zip(terms, encoded, strict=True)
    )
    joined = b"".join(bytes(row) for row in encoded)
    sequence_round_trip = joined.decode("utf-8") == "".join(terms)
    mean = sum(ratios) / len(ratios) if ratios else 0.0
    point_total = sum(points)
    if point_total == 0:
        weighted: float | None = None
        reason: str | None = _ZERO_CODE_POINTS
    else:
        weighted = sum(tokens) / point_total
        reason = None
    warning = mean > 0.50
    return Utf8TokenizerResult(
        terms=tuple(terms),
        byte_ids=encoded,
        code_point_counts=points,
        token_counts=tokens,
        ratios=ratios,
        round_trips=round_trips,
        sequence_round_trip=sequence_round_trip,
        unweighted_mean=mean,
        weighted_ratio=weighted,
        weighted_reason=reason,
        warning=warning,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(encoded, points, tokens, ratios, round_trips, mean, weighted, reason, warning),
    )


def _outputs(
    encoded: Sequence[Sequence[int]],
    points: Sequence[int],
    tokens: Sequence[int],
    ratios: Sequence[float],
    round_trips: Sequence[bool],
    mean: float,
    weighted: float | None,
    reason: str | None,
    warning: bool,
) -> tuple[OutputValue, ...]:
    byte_rows = tuple(
        (
            ScalarValue(state="finite", value=term_index, unit="index"),
            ScalarValue(state="finite", value=byte_index, unit="index"),
            ScalarValue(state="finite", value=byte_id, unit="token"),
        )
        for term_index, row in enumerate(encoded)
        for byte_index, byte_id in enumerate(row)
    )
    count_rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=points[index], unit="count"),
            ScalarValue(state="finite", value=tokens[index], unit="count"),
            ScalarValue(state="finite", value=ratios[index], unit="ratio"),
            ScalarValue(state="finite", value=1 if round_trips[index] else 0, unit="count"),
        )
        for index in range(len(points))
    )
    return (
        _table(
            "byte_ids",
            ("term_index", "byte_index", "byte_id"),
            ("int", "int", "int"),
            byte_rows,
        ),
        _table(
            "term_measurements",
            ("term_index", "code_point_count", "token_count", "ratio", "round_trip"),
            ("int", "int", "int", "finite_float", "int"),
            count_rows,
        ),
        _float("unweighted_mean", mean),
        _table(
            "weighted_ratio",
            ("weighted_ratio",),
            ("tagged_scalar",),
            ((_weighted(weighted, reason),),),
        ),
        _count("warning", 1 if warning else 0),
        _count("term_count", len(points)),
    )


def _float(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="ratio"),
    )


def _weighted(value: float | None, reason: str | None) -> ScalarValue:
    if value is None:
        return ScalarValue(state="unavailable", reason_code=reason or _ZERO_CODE_POINTS, unit="ratio")
    return ScalarValue(state="finite", value=value, unit="ratio")


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
