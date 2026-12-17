"""Thin Mode A handler for finite set operations."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import SETS_EXPERIMENT_ID
from utm_lab.estimates.finite_set_operations import (
    FiniteSets,
    estimate_finite_sets,
    evaluate_finite_sets,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "universe_count",
    "left_count",
    "right_count",
    "union_count",
    "intersection_count",
    "left_minus_right_count",
    "right_minus_left_count",
    "left_complement_count",
    "right_complement_count",
    "product_count",
    "union",
    "intersection",
    "left_minus_right",
    "right_minus_left",
    "left_complement",
    "right_complement",
    "product",
    "left_subset_of_right",
    "right_subset_of_left",
    "left_proper_subset_of_right",
    "right_proper_subset_of_left",
    "sets_equal",
)
_SUMMARY = "set operations, relations, and the Cartesian product hold"
_FAIL = "the finite set operations failed validation"


class FiniteSetHandler:
    """Evaluate one finite universe and check its ordered operations."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_finite_sets(parameters)
        measured = evaluate_finite_sets(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: FiniteSets, measured: FiniteSets) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != SETS_EXPERIMENT_ID:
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


def _properties_hold(estimate: FiniteSets, measured: FiniteSets) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    product_exact = len(estimate.product_pairs) == (
        len(estimate.left_values) * len(estimate.right_values)
    )
    return estimate == measured and measured.cardinality_identity == 1 and product_exact
