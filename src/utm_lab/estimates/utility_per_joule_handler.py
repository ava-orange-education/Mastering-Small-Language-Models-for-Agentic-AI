"""Thin Mode A handler for utility per joule."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import UTILITY_EXPERIMENT_ID
from utm_lab.estimates.utility_per_joule import (
    UtilityPerJoule,
    estimate_utility_per_joule,
    evaluate_utility_per_joule,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "dimension_count",
    "utility_numerator",
    "utility_denominator",
    "utility",
    "energy_uj",
    "energy_j",
    "efficiency_numerator",
    "efficiency_denominator",
    "utility_per_joule",
    "products",
)
_SUMMARY = "utility, energy, and utility per joule hold"
_FAIL = "the utility-per-joule estimate failed validation"


class UtilityPerJouleHandler:
    """Score one supplied task and check its energy boundary."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_utility_per_joule(parameters)
        measured = evaluate_utility_per_joule(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: UtilityPerJoule, measured: UtilityPerJoule) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != UTILITY_EXPERIMENT_ID:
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


def _properties_hold(estimate: UtilityPerJoule, measured: UtilityPerJoule) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    return estimate == measured
