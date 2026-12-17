"""Thin Mode A handler for tied-readout feature superposition."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import FEATURE_EXPERIMENT_ID
from utm_lab.estimates.feature_superposition import (
    FeatureSuperpositionResult,
    estimate_feature_superposition,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "gram",
    "reconstructions",
    "readouts",
    "signed_errors",
    "mse",
    "dimension",
    "feature_count",
    "case_count",
)
_ABSOLUTE = 1e-12
_RELATIVE = 1e-12


class FeatureSuperpositionHandler:
    """Map one admitted dictionary onto the tied linear readout."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_feature_superposition(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: FeatureSuperpositionResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = "finite Gram, readout, and error tables agree with G @ s"
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != FEATURE_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the superposition outputs failed validation",
                    reason=None if complete else "the superposition outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: FeatureSuperpositionResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    feature_count = estimate.feature_count
    dimension = estimate.dimension
    case_count = estimate.case_count
    if len(estimate.gram) != feature_count or any(len(row) != feature_count for row in estimate.gram):
        return False
    if len(estimate.activities) != case_count or len(estimate.readouts) != case_count:
        return False
    if len(estimate.reconstructions) != case_count or len(estimate.signed_errors) != case_count:
        return False
    if len(estimate.mse) != case_count:
        return False
    if not _finite_matrix(estimate.gram) or not _finite_matrix(estimate.reconstructions):
        return False
    if not _finite_matrix(estimate.readouts) or not _finite_matrix(estimate.signed_errors):
        return False
    if any(not math.isfinite(value) for value in estimate.mse):
        return False
    if not _tables_match(estimate):
        return False
    for activity, reconstruction, readout, signed_error, mse in zip(
        estimate.activities,
        estimate.reconstructions,
        estimate.readouts,
        estimate.signed_errors,
        estimate.mse,
        strict=True,
    ):
        if len(activity) != feature_count or len(readout) != feature_count:
            return False
        if len(signed_error) != feature_count or len(reconstruction) != dimension:
            return False
        predicted = _matvec(estimate.gram, activity)
        if any(not _near(actual, expected) for actual, expected in zip(readout, predicted, strict=True)):
            return False
        if any(not _near(actual, readout[index] - activity[index]) for index, actual in enumerate(signed_error)):
            return False
        mean_square = sum(value * value for value in signed_error) / feature_count
        if not _near(mse, mean_square):
            return False
    return True


def _tables_match(estimate: FeatureSuperpositionResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    gram = outputs["gram"].table
    reconstructions = outputs["reconstructions"].table
    readouts = outputs["readouts"].table
    errors = outputs["signed_errors"].table
    mse = outputs["mse"].table
    if gram is None or reconstructions is None or readouts is None or errors is None or mse is None:
        return False
    features = estimate.feature_count
    return (
        len(gram.rows) == features * features
        and len(reconstructions.rows) == estimate.case_count * estimate.dimension
        and len(readouts.rows) == estimate.case_count * features
        and len(errors.rows) == estimate.case_count * features
        and len(mse.rows) == estimate.case_count
    )


def _finite_matrix(matrix: tuple[tuple[float, ...], ...]) -> bool:
    return all(math.isfinite(value) for row in matrix for value in row)


def _matvec(matrix: tuple[tuple[float, ...], ...], vector: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(sum(row[index] * vector[index] for index in range(len(vector))) for row in matrix)


def _near(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _ABSOLUTE + _RELATIVE * abs(expected)
