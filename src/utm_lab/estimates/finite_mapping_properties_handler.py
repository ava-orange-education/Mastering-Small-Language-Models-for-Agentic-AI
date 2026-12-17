"""Thin Mode A handler for finite mapping properties."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import MAPPING_EXPERIMENT_ID
from utm_lab.estimates.finite_mapping_properties import (
    FiniteMapping,
    estimate_finite_mapping,
    evaluate_finite_mapping,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "domain_count",
    "codomain_count",
    "pair_count",
    "outgoing",
    "incoming",
    "image",
    "is_total",
    "is_single_valued",
    "is_function",
    "injective",
    "surjective",
    "bijective",
    "inverse_count",
)
_SUMMARY = "relation counts and function properties hold"
_FAIL = "the finite mapping classification failed validation"


class FiniteMappingHandler:
    """Classify one finite relation and check its reported properties."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_finite_mapping(parameters)
        measured = evaluate_finite_mapping(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: FiniteMapping,
    measured: FiniteMapping,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != MAPPING_EXPERIMENT_ID:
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


def _properties_hold(estimate: FiniteMapping, measured: FiniteMapping) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured and measured.round_trip == 1
