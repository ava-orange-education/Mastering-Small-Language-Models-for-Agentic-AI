"""Thin Mode A handler for population and weighted moments."""

import math
from fractions import Fraction

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.units import MOMENTS_EXPERIMENT_ID
from utm_lab.estimates.population_and_weighted_moments import (
    COMPARISON_TOLERANCE,
    PopulationMoments,
    estimate_population_moments,
    evaluate_population_moments,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "observations",
    "count",
    "population_mean",
    "population_variance",
    "population_standard_deviation",
    "distribution_mean",
    "distribution_variance",
    "distribution_standard_deviation",
)
_SUMMARY = "the aligned population and distribution moments hold"
_FAIL = "the population and weighted moments failed validation"
_UNIT = 10_000


class PopulationMomentsHandler:
    """Score one supplied list under both weighting conventions."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_population_moments(parameters)
        measured = evaluate_population_moments(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: PopulationMoments, measured: PopulationMoments) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != MOMENTS_EXPERIMENT_ID:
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


def _properties_hold(estimate: PopulationMoments, measured: PopulationMoments) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    values = measured.values
    masses = measured.masses_bps
    if len(values) != len(masses) or measured.count != len(values) or sum(masses) != _UNIT:
        return False
    population_mean = Fraction(sum(values), len(values))
    population_second = sum((Fraction(item) - population_mean) ** 2 for item in values)
    population_variance = population_second / len(values)
    weighted = sum(mass * value for value, mass in zip(values, masses, strict=True))
    distribution_mean = Fraction(weighted, _UNIT)
    distribution_variance = sum(
        Fraction(mass, _UNIT) * (Fraction(value) - distribution_mean) ** 2
        for value, mass in zip(values, masses, strict=True)
    )
    if not _matches(measured.population_mean, population_mean):
        return False
    if not _matches(measured.population_variance, population_variance):
        return False
    if not _matches(measured.distribution_mean, distribution_mean):
        return False
    if not _matches(measured.distribution_variance, distribution_variance):
        return False
    if population_variance.numerator < 0 or distribution_variance.numerator < 0:
        return False
    if not _close(measured.population_standard_deviation, population_variance):
        return False
    if not _close(measured.distribution_standard_deviation, distribution_variance):
        return False
    outputs = {item.output_id: item for item in measured.outputs}
    return _tables_hold(outputs, values, masses, measured)


def _matches(stored: tuple[int, int], value: Fraction) -> bool:
    return stored == (value.numerator, value.denominator) and value.denominator > 0


def _close(reported: float, variance: Fraction) -> bool:
    expected = math.sqrt(variance.numerator) / math.sqrt(variance.denominator)
    return math.isclose(
        reported,
        expected,
        rel_tol=COMPARISON_TOLERANCE,
        abs_tol=COMPARISON_TOLERANCE,
    )


def _tables_hold(
    outputs: dict[str, OutputValue],
    values: tuple[int, ...],
    masses: tuple[int, ...],
    measured: PopulationMoments,
) -> bool:
    observations = outputs["observations"].table
    count = outputs["count"].scalar
    if observations is None or count is None or count.value != len(values):
        return False
    for index, (value, mass) in enumerate(zip(values, masses, strict=True)):
        row = observations.rows[index]
        if tuple(cell.value for cell in row) != (index, value, mass):
            return False
    if len(observations.rows) != len(values):
        return False
    pairs = (
        ("population_mean", measured.population_mean),
        ("population_variance", measured.population_variance),
        ("distribution_mean", measured.distribution_mean),
        ("distribution_variance", measured.distribution_variance),
    )
    for output_id, ratio in pairs:
        table = outputs[output_id].table
        if table is None or len(table.rows) != 1:
            return False
        if tuple(cell.value for cell in table.rows[0]) != ratio:
            return False
    population = outputs["population_standard_deviation"].scalar
    distribution = outputs["distribution_standard_deviation"].scalar
    if population is None or distribution is None:
        return False
    return (
        population.value == measured.population_standard_deviation
        and distribution.value == measured.distribution_standard_deviation
    )
