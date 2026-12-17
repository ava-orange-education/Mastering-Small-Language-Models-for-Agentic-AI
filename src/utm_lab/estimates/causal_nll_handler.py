"""Thin Mode A handler for causal next-token NLL and predictive entropy."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import NLL_EXPERIMENT_ID
from utm_lab.estimates.causal_nll import CausalNllResult, estimate_causal_nll
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "probabilities",
    "entropies",
    "active_losses",
    "total_nll",
    "mean_nll",
    "perplexity",
    "token_count",
    "vocab_size",
    "active_count",
)
_ABSOLUTE = 1e-12
_RELATIVE = 1e-12


class CausalNllHandler:
    """Map one admitted request onto the reference NLL calculation."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_causal_nll(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: CausalNllResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "normalized probabilities, aligned active losses, finite reductions, "
        "and a finite or unavailable perplexity are present"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != NLL_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the NLL outputs failed validation",
                    reason=None if complete else "the NLL outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: CausalNllResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if not _tables_match(estimate):
        return False
    rows = estimate.token_count - 1
    if len(estimate.probabilities) != rows or len(estimate.entropies) != rows:
        return False
    if len(estimate.losses) != estimate.active_count or estimate.active_count < 1:
        return False
    if any(len(row) != estimate.vocab_size for row in estimate.probabilities):
        return False
    if any(len(row) != estimate.vocab_size for row in estimate.log_probabilities):
        return False
    for probabilities, log_probabilities, entropy in zip(
        estimate.probabilities,
        estimate.log_probabilities,
        estimate.entropies,
        strict=True,
    ):
        if not math.isfinite(entropy) or abs(sum(probabilities) - 1.0) > _band(1.0):
            return False
        if any(not math.isfinite(value) or value < 0.0 for value in probabilities):
            return False
        if any(not math.isfinite(value) for value in log_probabilities):
            return False
    total = 0.0
    previous = -1
    for loss, log_probabilities in (
        (loss, estimate.log_probabilities[loss.row_index]) for loss in estimate.losses
    ):
        if loss.row_index <= previous or loss.row_index >= rows:
            return False
        previous = loss.row_index
        if loss.target_position != loss.row_index + 1:
            return False
        if loss.target_id != estimate.tokens[loss.target_position]:
            return False
        if not 0 <= loss.target_id < estimate.vocab_size or not math.isfinite(loss.nll):
            return False
        expected = -log_probabilities[loss.target_id]
        if abs(loss.nll - expected) > _band(expected):
            return False
        total += loss.nll
    if not math.isfinite(estimate.total_nll) or not math.isfinite(estimate.mean_nll):
        return False
    if abs(estimate.total_nll - total) > _band(total):
        return False
    mean = total / estimate.active_count
    if abs(estimate.mean_nll - mean) > _band(mean):
        return False
    return _perplexity_matches(estimate)


def _tables_match(estimate: CausalNllResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    probabilities = outputs["probabilities"].table
    entropies = outputs["entropies"].table
    losses = outputs["active_losses"].table
    perplexity = outputs["perplexity"].table
    rows = estimate.token_count - 1
    if probabilities is None or entropies is None or losses is None or perplexity is None:
        return False
    if len(probabilities.rows) != rows * estimate.vocab_size or len(entropies.rows) != rows:
        return False
    if len(losses.rows) != estimate.active_count or len(perplexity.rows) != 1:
        return False
    cell = perplexity.rows[0][0]
    if estimate.perplexity is None:
        return cell.state == "unavailable" and cell.value is None and cell.reason_code == estimate.perplexity_reason
    return cell.state == "finite" and cell.value == estimate.perplexity


def _perplexity_matches(estimate: CausalNllResult) -> bool:
    try:
        expected = math.exp(estimate.mean_nll)
    except OverflowError:
        expected = None
    else:
        if not math.isfinite(expected):
            expected = None
    if expected is None:
        return estimate.perplexity is None and estimate.perplexity_reason == "binary64_overflow"
    if estimate.perplexity is None or estimate.perplexity_reason is not None:
        return False
    return math.isfinite(estimate.perplexity) and abs(estimate.perplexity - expected) <= _band(expected)


def _band(expected: float) -> float:
    return _ABSOLUTE + _RELATIVE * abs(expected)
