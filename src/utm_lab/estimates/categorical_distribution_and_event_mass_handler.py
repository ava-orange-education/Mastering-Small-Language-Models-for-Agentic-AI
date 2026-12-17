"""Thin Mode A handler for a supplied categorical distribution."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import CATEGORICAL_EXPERIMENT_ID
from utm_lab.estimates.categorical_distribution_and_event_mass import (
    CategoricalMass,
    estimate_categorical_mass,
    evaluate_categorical_mass,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "distribution",
    "target_id",
    "target_mass_bps",
    "event_ids",
    "complement_ids",
    "event_mass_bps",
    "complement_mass_bps",
)
_SUMMARY = "the aligned masses, target, and event partition hold"
_FAIL = "the categorical distribution and event mass failed validation"
_UNIT = 10_000


class CategoricalMassHandler:
    """Read one supplied distribution without sampling or normalizing."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_categorical_mass(parameters)
        measured = evaluate_categorical_mass(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: CategoricalMass, measured: CategoricalMass) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != CATEGORICAL_EXPERIMENT_ID:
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


def _properties_hold(estimate: CategoricalMass, measured: CategoricalMass) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    identifiers = measured.vocabulary_ids
    masses = measured.masses_bps
    if len(identifiers) != len(masses) or sum(masses) != _UNIT:
        return False
    lookup = dict(zip(identifiers, masses, strict=True))
    if measured.target_id not in lookup or measured.target_mass_bps != lookup[measured.target_id]:
        return False
    event = set(measured.event_ids)
    complement = set(measured.complement_ids)
    if event & complement or event | complement != set(identifiers):
        return False
    if measured.event_ids != tuple(item for item in identifiers if item in event):
        return False
    if measured.complement_ids != tuple(item for item in identifiers if item in complement):
        return False
    event_mass = sum(lookup[item] for item in measured.event_ids)
    complement_mass = sum(lookup[item] for item in measured.complement_ids)
    if measured.event_mass_bps != event_mass or measured.complement_mass_bps != complement_mass:
        return False
    if event_mass + complement_mass != _UNIT:
        return False
    if not measured.event_ids and measured.event_mass_bps != 0:
        return False
    return bool(measured.complement_ids) or measured.complement_mass_bps == 0
