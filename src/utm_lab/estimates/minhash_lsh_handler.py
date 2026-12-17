"""Thin Mode A handler for exact Jaccard, MinHash, and LSH comparison."""

from fractions import Fraction
from itertools import combinations

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.units import MINHASH_EXPERIMENT_ID
from utm_lab.estimates.minhash_lsh import (
    MinhashLshResult,
    estimate_minhash_lsh,
    token_shingles,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "excluded_documents",
    "pair_comparisons",
    "true_positive",
    "false_positive",
    "false_negative",
    "eligible_count",
    "document_count",
    "shingle_width",
    "signature_length",
    "band_count",
    "precision",
    "recall",
)
_ZERO_PREDICTED = "zero_predicted_positive_count"
_ZERO_ACTUAL = "zero_actual_positive_count"


class MinHashLshHandler:
    """Compare one admitted document list and check the pair arithmetic."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_minhash_lsh(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, parameters))


def _passed_checks(
    estimate: MinhashLshResult,
    parameters: dict[str, object],
) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present, parameters)
    summary = (
        "pair order, exact counts, signature-match bounds, candidate and verification "
        "flags, confusion counts, and available or unavailable ratios agree"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != MINHASH_EXPERIMENT_ID:
            continue
        for declared in experiment.relevant_checks:
            if declared.scope != "per_run" or not declared.mandatory:
                continue
            evidence.append(
                CheckEvidence(
                    check_id=declared.check_id,
                    revision=declared.revision,
                    scope=declared.scope,
                    status="pass" if complete else "fail",
                    mandatory=True,
                    expected_summary=summary,
                    actual_summary=summary if complete else "the MinHash outputs failed validation",
                    reason=None if complete else "the MinHash outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(
    estimate: MinhashLshResult,
    present: set[str],
    parameters: dict[str, object],
) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    documents = parameters.get("documents")
    if not isinstance(documents, (list, tuple)) or tuple(documents) != estimate.documents:
        return False
    if estimate.shingle_width != parameters.get("shingle_width"):
        return False
    if estimate.signature_length != parameters.get("signature_length"):
        return False
    if estimate.band_count != parameters.get("band_count"):
        return False
    if estimate.threshold != parameters.get("threshold"):
        return False
    indexed: list[tuple[int, frozenset[tuple[str, ...]]]] = []
    excluded: list[int] = []
    for index, document in enumerate(estimate.documents):
        parts = document.split()
        if not parts:
            excluded.append(index)
            continue
        indexed.append((index, token_shingles(parts, estimate.shingle_width)))
    if tuple(excluded) != estimate.excluded_indices:
        return False
    if estimate.eligible_count != len(indexed):
        return False
    expected_pairs = list(combinations(indexed, 2))
    if len(estimate.pairs) != len(expected_pairs):
        return False
    true_positive = 0
    false_positive = 0
    false_negative = 0
    for pair, (left, right) in zip(estimate.pairs, expected_pairs, strict=True):
        left_index, left_shingles = left
        right_index, right_shingles = right
        if pair.left_index != left_index or pair.right_index != right_index:
            return False
        if pair.left_index >= pair.right_index:
            return False
        intersection = len(left_shingles & right_shingles)
        union = len(left_shingles | right_shingles)
        if pair.intersection_count != intersection or pair.union_count != union:
            return False
        if union == 0 or pair.jaccard != intersection / union:
            return False
        exact_hit = Fraction(intersection, union) >= Fraction(estimate.threshold)
        if pair.exact_hit != exact_hit:
            return False
        if not 0 <= pair.signature_matches <= estimate.signature_length:
            return False
        if pair.minhash_estimate != pair.signature_matches / estimate.signature_length:
            return False
        if pair.verified != (pair.lsh_candidate and pair.exact_hit):
            return False
        if pair.lsh_candidate and pair.exact_hit:
            true_positive += 1
        elif pair.lsh_candidate:
            false_positive += 1
        elif pair.exact_hit:
            false_negative += 1
    if (estimate.true_positive, estimate.false_positive, estimate.false_negative) != (
        true_positive,
        false_positive,
        false_negative,
    ):
        return False
    if not _ratio_ok(
        estimate.precision,
        estimate.precision_reason,
        true_positive,
        true_positive + false_positive,
        _ZERO_PREDICTED,
    ):
        return False
    if not _ratio_ok(
        estimate.recall,
        estimate.recall_reason,
        true_positive,
        true_positive + false_negative,
        _ZERO_ACTUAL,
    ):
        return False
    return _outputs_match(estimate)


def _ratio_ok(
    value: float | None,
    reason: str | None,
    numerator: int,
    denominator: int,
    zero_reason: str,
) -> bool:
    if denominator == 0:
        return value is None and reason == zero_reason
    return value == numerator / denominator and reason is None


def _outputs_match(estimate: MinhashLshResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    if not _rows_match(outputs.get("excluded_documents"), tuple((index,) for index in estimate.excluded_indices)):
        return False
    expected_pairs = tuple(
        (
            pair.left_index,
            pair.right_index,
            pair.intersection_count,
            pair.union_count,
            pair.jaccard,
            pair.signature_matches,
            pair.minhash_estimate,
            1 if pair.exact_hit else 0,
            1 if pair.lsh_candidate else 0,
            1 if pair.verified else 0,
        )
        for pair in estimate.pairs
    )
    if not _rows_match(outputs.get("pair_comparisons"), expected_pairs):
        return False
    counts = {
        "true_positive": estimate.true_positive,
        "false_positive": estimate.false_positive,
        "false_negative": estimate.false_negative,
        "eligible_count": estimate.eligible_count,
        "document_count": len(estimate.documents),
        "shingle_width": estimate.shingle_width,
        "signature_length": estimate.signature_length,
        "band_count": estimate.band_count,
    }
    for output_id, expected in counts.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.state != "finite" or scalar.value != expected:
            return False
    return _tagged_ok(outputs.get("precision"), estimate.precision, estimate.precision_reason) and _tagged_ok(
        outputs.get("recall"),
        estimate.recall,
        estimate.recall_reason,
    )


def _rows_match(output: OutputValue | None, expected: tuple[tuple[object, ...], ...]) -> bool:
    if output is None or output.table is None or len(output.table.rows) != len(expected):
        return False
    for row, values in zip(output.table.rows, expected, strict=True):
        if tuple(cell.value for cell in row) != values:
            return False
        if any(cell.state != "finite" for cell in row):
            return False
    return True


def _tagged_ok(output: OutputValue | None, value: float | None, reason: str | None) -> bool:
    if output is None or output.table is None or len(output.table.rows) != 1:
        return False
    cell = output.table.rows[0][0]
    if value is None:
        return cell.state == "unavailable" and cell.value is None and cell.reason_code == reason
    return cell.state == "finite" and cell.value == value and cell.reason_code is None
