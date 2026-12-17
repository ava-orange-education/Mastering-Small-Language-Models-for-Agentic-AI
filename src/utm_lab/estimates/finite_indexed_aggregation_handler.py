"""Thin Mode A handler for finite indexed aggregation."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import AGGREGATION_EXPERIMENT_ID
from utm_lab.estimates.finite_indexed_aggregation import (
    IndexedAggregation,
    estimate_indexed_aggregation,
    evaluate_indexed_aggregation,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "count",
    "sum",
    "product",
    "indexed_values",
    "minimum",
    "maximum",
    "argmin",
    "argmax",
)
_SUMMARY = "the exact aggregates and every extremum index hold"
_FAIL = "the finite indexed aggregation failed validation"


class IndexedAggregationHandler:
    """Aggregate one integer list and retain every tied index."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_indexed_aggregation(parameters)
        measured = evaluate_indexed_aggregation(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: IndexedAggregation,
    measured: IndexedAggregation,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != AGGREGATION_EXPERIMENT_ID:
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
                    actual_summary=_SUMMARY if complete else _FAIL,
                    evidence_reference=estimate.evidence if complete else None,
                    reason=None if complete else _FAIL,
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: IndexedAggregation, measured: IndexedAggregation) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    product = 1
    for item in measured.values:
        product *= item
    if measured.count != len(measured.values) or measured.total != sum(measured.values):
        return False
    if measured.product != product:
        return False
    if not measured.values:
        return (
            measured.minimum is None
            and measured.maximum is None
            and measured.argmin is None
            and measured.argmax is None
        )
    expected_min = tuple(
        index for index, item in enumerate(measured.values) if item == measured.minimum
    )
    expected_max = tuple(
        index for index, item in enumerate(measured.values) if item == measured.maximum
    )
    return measured.argmin == expected_min and measured.argmax == expected_max
