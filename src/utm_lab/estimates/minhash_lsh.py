"""Exact shingle Jaccard, MinHash, and banded LSH for supplied documents.

Tokens keep their case and are split on whitespace. Distinct contiguous
shingles are tuples. A nonempty document shorter than the shingle width
contributes one tuple of all its tokens. Empty and whitespace-only documents
are reported and excluded from indexing, pairs, and scores. That exclusion is
an explicit adaptation of the listing.

Exact Jaccard is intersection_count / union_count. The inclusive threshold
uses fractions.Fraction: Fraction(intersection, union) is compared with
Fraction(threshold), which is the exact rational named by the binary64 value.
The displayed float is not the decision.

Each distinct shingle tuple s uses
BLAKE2b(repr(s).encode("utf-8"), digest_size=8). x is the unsigned big-endian
integer of that digest. p = 2**61 - 1. A local Random(42) draws every a_i with
randint(1, p - 1), then every beta_i with randint(0, p - 1). The same family
is reused for every eligible document. signature_i is the minimum of
(a_i * x + beta_i) % p over that document's shingles.
"""

import hashlib
import math
import random
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import combinations
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
)

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import MINHASH_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_DOCUMENTS = 8
_MAX_BYTES = 64
_MAX_TOKENS = 20
_MAX_SHINGLES = 16
_MAX_SIGNATURE = 128
_MAX_BANDS = 32
_MAX_PAIRS = 6
_MAX_WORK = 2048
_SERIALIZED_CELL_BYTES = 100
_SERIALIZED_OVERHEAD_BYTES = 2_000
_MAX_SERIALIZED_BYTES = 7_000
_PRIME = 2**61 - 1
_SEED = 42
_LABEL = "deterministic exact shingle Jaccard, MinHash, and LSH comparison"
_ZERO_PREDICTED = "zero_predicted_positive_count"
_ZERO_ACTUAL = "zero_actual_positive_count"
_DERIVED_KEYS = ("document_count",)
_RECORDED_ASSUMPTIONS = (
    "Tokens are case-preserving whitespace splits. Distinct contiguous shingles are tuples.",
    "A nonempty document shorter than the shingle width uses one tuple of all its tokens.",
    "Empty and whitespace-only documents are excluded from indexing, pairs, and scores.",
    "That exclusion is an explicit adaptation of the listing. Supplied documents stay intact.",
    "J = intersection_count / union_count. The inclusive test uses Fraction(intersection, union).",
    "Fraction(threshold) is the exact binary64 rational. The displayed float is not the decision.",
    "digest = BLAKE2b(repr(s).encode('utf-8'), digest_size=8). x is unsigned and big-endian.",
    "p = 2**61 - 1. Random(42) draws every a_i in [1, p - 1], then every beta_i in [0, p - 1].",
    "signature_i = min((a_i * x + beta_i) % p). Bands have length k/b. One equal band is a candidate.",
    "Verification is a candidate whose exact Jaccard meets the threshold. A miss that meets it is a FN.",
    "precision = TP / (TP + FP), reason zero_predicted_positive_count when that denominator is zero.",
    "recall = TP / (TP + FN), reason zero_actual_positive_count when that denominator is zero.",
    (
        "Bounds: 0 through 8 documents; 64 UTF-8 bytes; 20 tokens; 16 distinct shingles; "
        "signature length 128; 32 bands; 6 eligible pairs; work is (shingles + pairs) * k, "
        "at most 2048; serialized bytes are (4 * pairs + (k * documents) // 32 + shingles + 8) "
        "* 100 + 2000, at most 7000."
    ),
)


class PairComparison(BaseModel):
    """One eligible pair, with exact Jaccard and the MinHash and LSH decisions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    left_index: StrictInt
    right_index: StrictInt
    intersection_count: StrictInt
    union_count: StrictInt
    jaccard: StrictFloat
    signature_matches: StrictInt
    minhash_estimate: StrictFloat
    exact_hit: StrictBool
    lsh_candidate: StrictBool
    verified: StrictBool


class MinhashLshResult(BaseModel):
    """Pair decisions and the confusion counts against the exact threshold."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    documents: tuple[StrictStr, ...]
    excluded_indices: tuple[int, ...]
    pairs: tuple[PairComparison, ...]
    true_positive: StrictInt
    false_positive: StrictInt
    false_negative: StrictInt
    precision: float | None
    precision_reason: StrictStr | None
    recall: float | None
    recall_reason: StrictStr | None
    shingle_width: StrictInt
    signature_length: StrictInt
    band_count: StrictInt
    threshold: float
    eligible_count: StrictInt
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_minhash_lsh(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and bound the request before any MinHash computation."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    _present_dimensions(supplied)
    resolved = _checked(experiment, supplied)
    documents = _documents(resolved["documents"])
    width = _positive_int("shingle_width", resolved["shingle_width"])
    signature = _positive_int("signature_length", resolved["signature_length"])
    bands = _positive_int("band_count", resolved["band_count"])
    threshold = _threshold(resolved["threshold"])
    _divisible(signature, bands)
    _bounds(documents, width, signature, bands)
    if claimed["document_count"] is not None and claimed["document_count"] != len(documents):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "document_count does not match the supplied documents",
        )
    resolved["documents"] = documents
    resolved["document_count"] = len(documents)
    resolved["shingle_width"] = width
    resolved["signature_length"] = signature
    resolved["band_count"] = bands
    resolved["threshold"] = threshold
    return _checked(experiment, resolved)


def estimate_minhash_lsh(
    raw: Mapping[str, Any] | None = None,
) -> MinhashLshResult:
    """Validate a document list, then compare its eligible pairs."""
    experiment = _descriptor()
    resolved = resolve_minhash_lsh(experiment, {} if raw is None else raw)
    return _compare(experiment, resolved)


def token_shingles(tokens: Sequence[str], width: int) -> frozenset[tuple[str, ...]]:
    """Distinct contiguous token tuples, or one short-document tuple."""
    if not tokens:
        return frozenset()
    if len(tokens) < width:
        return frozenset((tuple(tokens),))
    return frozenset(tuple(tokens[index : index + width]) for index in range(len(tokens) - width + 1))


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == MINHASH_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged MinHash descriptor is missing")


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


def _present_dimensions(supplied: Mapping[str, Any]) -> None:
    if "documents" in supplied:
        _documents(supplied["documents"])
    if "shingle_width" in supplied:
        _positive_int("shingle_width", supplied["shingle_width"])
    if "signature_length" in supplied:
        _positive_int("signature_length", supplied["signature_length"])
    if "band_count" in supplied:
        _positive_int("band_count", supplied["band_count"])
    if "threshold" in supplied:
        _threshold(supplied["threshold"])
    if "signature_length" in supplied and "band_count" in supplied:
        signature = supplied["signature_length"]
        bands = supplied["band_count"]
        if type(signature) is int and type(bands) is int and signature > 0 and bands > 0:
            _divisible(signature, bands)


def _documents(value: object) -> tuple[str, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "documents rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "documents requires a list")
    documents: list[str] = []
    for item in value:
        if type(item) is not str:
            raise ContractViolation("INVALID_PARAMETER", "documents must be strings")
        if _lone_surrogate(item):
            raise ContractViolation("INVALID_PARAMETER", "lone surrogate")
        documents.append(item)
    return tuple(documents)


def _lone_surrogate(document: str) -> bool:
    return any(0xD800 <= ord(character) <= 0xDFFF for character in document)


def _positive_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if value <= 0:
        raise ContractViolation("INVALID_PARAMETER", f"{name} must be positive")
    return value


def _threshold(value: object) -> float:
    if type(value) is not float:
        raise ContractViolation("INVALID_PARAMETER", "threshold requires a float")
    if not math.isfinite(value):
        raise ContractViolation("INVALID_PARAMETER", "threshold rejects nonfinite values")
    if value < 0.0 or value > 1.0:
        raise ContractViolation("INVALID_PARAMETER", "threshold is outside [0, 1]")
    return value


def _divisible(signature_length: int, band_count: int) -> None:
    if signature_length % band_count != 0:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "signature length is not divisible by the band count",
        )


def _bounds(documents: Sequence[str], width: int, signature: int, bands: int) -> None:
    if len(documents) > _MAX_DOCUMENTS:
        raise ContractViolation("INVALID_PARAMETER", "document count exceeds the declared bound")
    if _utf8_size(documents) > _MAX_BYTES:
        raise ContractViolation("INVALID_PARAMETER", "byte count exceeds the declared bound")
    _eligible, tokens, shingles = _profile(documents, width)
    if tokens > _MAX_TOKENS:
        raise ContractViolation("INVALID_PARAMETER", "token count exceeds the declared bound")
    if shingles > _MAX_SHINGLES:
        raise ContractViolation("INVALID_PARAMETER", "shingle count exceeds the declared bound")
    if signature > _MAX_SIGNATURE:
        raise ContractViolation("INVALID_PARAMETER", "signature length exceeds the declared bound")
    if bands > _MAX_BANDS:
        raise ContractViolation("INVALID_PARAMETER", "band count exceeds the declared bound")
    pairs = _pair_count(len(_eligible))
    if pairs > _MAX_PAIRS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "eligible pair count exceeds the declared bound",
        )
    if _work(shingles, pairs, signature) > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "minhash work exceeds the declared bound")
    if _serialized_bytes(len(documents), pairs, shingles, signature) > _MAX_SERIALIZED_BYTES:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized minhash comparison exceeds the declared bound",
        )


def _utf8_size(documents: Sequence[str]) -> int:
    return sum(len(document.encode("utf-8")) for document in documents)


def _profile(documents: Sequence[str], width: int) -> tuple[tuple[int, ...], int, int]:
    eligible: list[int] = []
    tokens = 0
    shingles = 0
    for index, document in enumerate(documents):
        parts = document.split()
        tokens += len(parts)
        if not parts:
            continue
        eligible.append(index)
        shingles += len(token_shingles(parts, width))
    return tuple(eligible), tokens, shingles


def _pair_count(eligible: int) -> int:
    return eligible * (eligible - 1) // 2


def _work(shingles: int, pairs: int, signature_length: int) -> int:
    return (shingles + pairs) * signature_length


def _serialized_bytes(documents: int, pairs: int, shingles: int, signature_length: int) -> int:
    elements = 4 * pairs + (signature_length * documents) // 32 + shingles + 8
    return elements * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES


def _compare(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> MinhashLshResult:
    documents = tuple(resolved["documents"])
    width = resolved["shingle_width"]
    signature_length = resolved["signature_length"]
    bands = resolved["band_count"]
    threshold = resolved["threshold"]
    indexed: list[tuple[int, frozenset[tuple[str, ...]]]] = []
    excluded: list[int] = []
    for index, document in enumerate(documents):
        parts = document.split()
        if not parts:
            excluded.append(index)
            continue
        indexed.append((index, token_shingles(parts, width)))
    slopes, intercepts = _coefficients(signature_length)
    signatures = {
        index: _signature(shingles, slopes, intercepts) for index, shingles in indexed
    }
    pairs = tuple(
        _pair(left, right, signatures, threshold, signature_length, bands)
        for left, right in combinations(indexed, 2)
    )
    true_positive = sum(pair.lsh_candidate and pair.exact_hit for pair in pairs)
    false_positive = sum(pair.lsh_candidate and not pair.exact_hit for pair in pairs)
    false_negative = sum(not pair.lsh_candidate and pair.exact_hit for pair in pairs)
    precision, precision_reason = _ratio(
        true_positive,
        true_positive + false_positive,
        _ZERO_PREDICTED,
    )
    recall, recall_reason = _ratio(true_positive, true_positive + false_negative, _ZERO_ACTUAL)
    return MinhashLshResult(
        documents=documents,
        excluded_indices=tuple(excluded),
        pairs=pairs,
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=precision,
        precision_reason=precision_reason,
        recall=recall,
        recall_reason=recall_reason,
        shingle_width=width,
        signature_length=signature_length,
        band_count=bands,
        threshold=threshold,
        eligible_count=len(indexed),
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            documents,
            excluded,
            pairs,
            true_positive,
            false_positive,
            false_negative,
            precision,
            precision_reason,
            recall,
            recall_reason,
            width,
            signature_length,
            bands,
        ),
    )


def _pair(
    left: tuple[int, frozenset[tuple[str, ...]]],
    right: tuple[int, frozenset[tuple[str, ...]]],
    signatures: Mapping[int, tuple[int, ...]],
    threshold: float,
    signature_length: int,
    bands: int,
) -> PairComparison:
    left_index, left_shingles = left
    right_index, right_shingles = right
    intersection = len(left_shingles & right_shingles)
    union = len(left_shingles | right_shingles)
    exact_hit = Fraction(intersection, union) >= Fraction(threshold)
    left_signature = signatures[left_index]
    right_signature = signatures[right_index]
    matches = sum(item == other for item, other in zip(left_signature, right_signature, strict=True))
    width = signature_length // bands
    candidate = any(
        left_signature[band * width : (band + 1) * width]
        == right_signature[band * width : (band + 1) * width]
        for band in range(bands)
    )
    return PairComparison(
        left_index=left_index,
        right_index=right_index,
        intersection_count=intersection,
        union_count=union,
        jaccard=intersection / union,
        signature_matches=matches,
        minhash_estimate=matches / signature_length,
        exact_hit=exact_hit,
        lsh_candidate=candidate,
        verified=candidate and exact_hit,
    )


def _coefficients(signature_length: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    generator = random.Random(_SEED)
    slopes = tuple(generator.randint(1, _PRIME - 1) for _ in range(signature_length))
    intercepts = tuple(generator.randint(0, _PRIME - 1) for _ in range(signature_length))
    return slopes, intercepts


def _signature(
    shingles: frozenset[tuple[str, ...]],
    slopes: Sequence[int],
    intercepts: Sequence[int],
) -> tuple[int, ...]:
    keys = tuple(_shingle_key(shingle) for shingle in shingles)
    return tuple(
        min((slope * key + intercept) % _PRIME for key in keys)
        for slope, intercept in zip(slopes, intercepts, strict=True)
    )


def _shingle_key(shingle: tuple[str, ...]) -> int:
    digest = hashlib.blake2b(repr(shingle).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _ratio(numerator: int, denominator: int, reason: str) -> tuple[float | None, str | None]:
    if denominator == 0:
        return None, reason
    return numerator / denominator, None


def _outputs(
    documents: Sequence[str],
    excluded: Sequence[int],
    pairs: Sequence[PairComparison],
    true_positive: int,
    false_positive: int,
    false_negative: int,
    precision: float | None,
    precision_reason: str | None,
    recall: float | None,
    recall_reason: str | None,
    width: int,
    signature_length: int,
    bands: int,
) -> tuple[OutputValue, ...]:
    excluded_rows = tuple(
        (ScalarValue(state="finite", value=index, unit="index"),) for index in excluded
    )
    pair_rows = tuple(
        (
            ScalarValue(state="finite", value=pair.left_index, unit="index"),
            ScalarValue(state="finite", value=pair.right_index, unit="index"),
            ScalarValue(state="finite", value=pair.intersection_count, unit="count"),
            ScalarValue(state="finite", value=pair.union_count, unit="count"),
            ScalarValue(state="finite", value=pair.jaccard, unit="ratio"),
            ScalarValue(state="finite", value=pair.signature_matches, unit="count"),
            ScalarValue(state="finite", value=pair.minhash_estimate, unit="ratio"),
            ScalarValue(state="finite", value=1 if pair.exact_hit else 0, unit="count"),
            ScalarValue(state="finite", value=1 if pair.lsh_candidate else 0, unit="count"),
            ScalarValue(state="finite", value=1 if pair.verified else 0, unit="count"),
        )
        for pair in pairs
    )
    eligible = len(documents) - len(excluded)
    return (
        _table("excluded_documents", ("document_index",), ("int",), excluded_rows),
        _table(
            "pair_comparisons",
            (
                "left_index",
                "right_index",
                "intersection_count",
                "union_count",
                "jaccard",
                "signature_matches",
                "minhash_estimate",
                "exact_hit",
                "lsh_candidate",
                "verified",
            ),
            (
                "int",
                "int",
                "int",
                "int",
                "finite_float",
                "int",
                "finite_float",
                "int",
                "int",
                "int",
            ),
            pair_rows,
        ),
        _count("true_positive", true_positive),
        _count("false_positive", false_positive),
        _count("false_negative", false_negative),
        _count("eligible_count", eligible),
        _count("document_count", len(documents)),
        _count("shingle_width", width),
        _count("signature_length", signature_length),
        _count("band_count", bands),
        _table(
            "precision",
            ("precision",),
            ("tagged_scalar",),
            ((_tagged(precision, precision_reason, _ZERO_PREDICTED),),),
        ),
        _table(
            "recall",
            ("recall",),
            ("tagged_scalar",),
            ((_tagged(recall, recall_reason, _ZERO_ACTUAL),),),
        ),
    )


def _tagged(value: float | None, reason: str | None, fallback: str) -> ScalarValue:
    if value is None:
        return ScalarValue(state="unavailable", reason_code=reason or fallback, unit="ratio")
    return ScalarValue(state="finite", value=value, unit="ratio")


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
