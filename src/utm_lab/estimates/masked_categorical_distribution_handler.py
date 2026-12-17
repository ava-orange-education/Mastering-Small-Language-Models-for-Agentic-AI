"""Thin Mode A handler for the masked categorical distribution."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import MASKED_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import masked_softmax
from utm_lab.estimates.masked_categorical_distribution import (
    MaskedCategoricalResult,
    estimate_masked_categorical,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = ("probabilities", "admitted_count", "probability_sum")
_RELATIVE = 1e-12
_ABSOLUTE = 1e-12
_SUMMARY = (
    "output alignment, finite probabilities in [0,1], exact forbidden zeros, "
    "admitted count, and probability normalization within the declared tolerance hold"
)


class MaskedCategoricalHandler:
    """Normalize one masked row and check the categorical probabilities."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_masked_categorical(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: MaskedCategoricalResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != MASKED_EXPERIMENT_ID:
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
                    expected_summary=_SUMMARY,
                    actual_summary=_SUMMARY if complete else "the categorical outputs failed validation",
                    reason=None if complete else "the categorical outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: MaskedCategoricalResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if len(estimate.probabilities) != len(estimate.logits) or len(estimate.mask) != len(estimate.logits):
        return False
    if estimate.admitted_count != sum(estimate.mask):
        return False
    expected = masked_softmax((estimate.logits,), (estimate.mask,))[0]
    if estimate.probabilities != expected:
        return False
    total = math.fsum(estimate.probabilities)
    if not _close(total, 1.0) or not _close(estimate.probability_sum, total):
        return False
    for probability, keep in zip(estimate.probabilities, estimate.mask, strict=True):
        if type(probability) is not float or not math.isfinite(probability):
            return False
        if probability < 0.0 or probability > 1.0:
            return False
        if not keep and probability != 0.0:
            return False
    return _outputs_match(estimate)


def _outputs_match(estimate: MaskedCategoricalResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    table = outputs["probabilities"].table
    if table is None or len(table.rows) != len(estimate.probabilities):
        return False
    for row, probability in zip(table.rows, estimate.probabilities, strict=True):
        if row[0].state != "finite" or row[0].value != probability:
            return False
    return _scalar(outputs["admitted_count"].scalar, estimate.admitted_count) and _close_scalar(
        outputs["probability_sum"].scalar,
        estimate.probability_sum,
    )


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE)


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value


def _close_scalar(cell: object, value: float) -> bool:
    return (
        cell is not None
        and cell.state == "finite"
        and type(cell.value) is float
        and _close(cell.value, value)
    )
