"""Thin Mode A handler for source-mixture probabilities and budget planning."""

import math
from fractions import Fraction

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import SOURCE_MIXTURE_EXPERIMENT_ID
from utm_lab.estimates.source_mixture import (
    SourceMixtureResult,
    estimate_source_mixture,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "source_plan",
    "source_count",
    "positive_count",
    "budget",
    "alpha",
)
_TOLERANCE = 1e-12


class SourceMixtureHandler:
    """Plan one admitted source mixture and check the integer allocation."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_source_mixture(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, parameters))


def _passed_checks(
    estimate: SourceMixtureResult,
    parameters: dict[str, object],
) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present, parameters)
    summary = (
        "source order, finite probabilities and quotas, zero-mass exclusion, "
        "exact budget conservation, and largest-remainder counts agree"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != SOURCE_MIXTURE_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the mixture outputs failed validation",
                    reason=None if complete else "the mixture outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(
    estimate: SourceMixtureResult,
    present: set[str],
    parameters: dict[str, object],
) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    masses = parameters.get("masses")
    if not isinstance(masses, (list, tuple)) or tuple(masses) != estimate.masses:
        return False
    if estimate.alpha != parameters.get("alpha") or estimate.budget != parameters.get("budget"):
        return False
    if len(estimate.probabilities) != len(estimate.masses):
        return False
    if len(estimate.quotas) != len(estimate.masses) or len(estimate.counts) != len(estimate.masses):
        return False
    weights = _weights(estimate.masses, estimate.alpha)
    total = sum(weights, start=Fraction(0))
    if total <= 0:
        return False
    if sum(estimate.counts) != estimate.budget:
        return False
    if estimate.positive_count != sum(mass > 0 for mass in estimate.masses):
        return False
    probability_total = Fraction(0)
    for index, mass in enumerate(estimate.masses):
        quota = Fraction(estimate.budget) * weights[index] / total
        probability = weights[index] / total
        probability_total += probability
        if not math.isfinite(estimate.probabilities[index]) or not math.isfinite(estimate.quotas[index]):
            return False
        if not math.isclose(
            estimate.probabilities[index],
            float(probability),
            rel_tol=_TOLERANCE,
            abs_tol=_TOLERANCE,
        ):
            return False
        if not math.isclose(
            estimate.quotas[index],
            float(quota),
            rel_tol=_TOLERANCE,
            abs_tol=_TOLERANCE,
        ):
            return False
        floor = math.floor(quota)
        ceiling = math.ceil(quota)
        count = estimate.counts[index]
        if count < 0 or count < floor or count > ceiling:
            return False
        if mass == 0 and (probability != 0 or quota != 0 or count != 0):
            return False
    if probability_total != 1:
        return False
    return _outputs_match(estimate)


def _weights(masses: tuple[int, ...], alpha: float) -> tuple[Fraction, ...]:
    weights: list[Fraction] = []
    for mass in masses:
        if mass == 0:
            weights.append(Fraction(0))
        elif alpha == 0.0:
            weights.append(Fraction(1))
        elif alpha == 1.0:
            weights.append(Fraction(mass))
        else:
            weights.append(Fraction(float(mass) ** alpha))
    return tuple(weights)


def _outputs_match(estimate: SourceMixtureResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    plan = outputs["source_plan"]
    if plan.table is None or len(plan.table.rows) != len(estimate.masses):
        return False
    for index, row in enumerate(plan.table.rows):
        expected = (
            index,
            estimate.masses[index],
            estimate.probabilities[index],
            estimate.quotas[index],
            estimate.counts[index],
        )
        if tuple(cell.value for cell in row) != expected:
            return False
        if any(cell.state != "finite" for cell in row):
            return False
    counts = {
        "source_count": len(estimate.masses),
        "positive_count": estimate.positive_count,
        "budget": estimate.budget,
    }
    for output_id, expected in counts.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.state != "finite" or scalar.value != expected:
            return False
    alpha = outputs["alpha"].scalar
    return alpha is not None and alpha.state == "finite" and alpha.value == estimate.alpha
