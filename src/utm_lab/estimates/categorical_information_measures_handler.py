"""Thin Mode A handler for categorical information measures."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import INFORMATION_EXPERIMENT_ID
from utm_lab.estimates.categorical_information_measures import (
    COMPARISON_TOLERANCE,
    InformationMeasures,
    estimate_information_measures,
    evaluate_information_measures,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "classes",
    "target_id",
    "entropy_p",
    "entropy_q",
    "cross_entropy",
    "forward_kl",
    "reverse_kl",
    "target_nll",
)
_SUMMARY = "the aligned entropies, divergences, and target nll hold"
_FAIL = "the categorical information measures failed validation"
_UNIT = 10_000
_ZERO_Q = "zero_q_support"
_ZERO_P = "zero_p_support"
_ZERO_TARGET = "zero_q_target"


class CategoricalInformationHandler:
    """Score supplied masses with natural logarithms and no smoothing."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_information_measures(parameters)
        measured = evaluate_information_measures(parameters)
        checks = _passed_checks(estimate, measured)
        return HandlerResult(outputs=estimate.outputs, checks=checks)


def _passed_checks(
    estimate: InformationMeasures,
    measured: InformationMeasures,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != INFORMATION_EXPERIMENT_ID:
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


def _properties_hold(estimate: InformationMeasures, measured: InformationMeasures) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    identifiers = measured.vocabulary_ids
    p_masses = measured.p_masses_bps
    q_masses = measured.q_masses_bps
    if len(identifiers) != len(p_masses) or len(identifiers) != len(q_masses):
        return False
    if sum(p_masses) != _UNIT or sum(q_masses) != _UNIT:
        return False
    if measured.target_id not in identifiers:
        return False
    zero_q = tuple(
        identifier
        for identifier, p_mass, q_mass in zip(identifiers, p_masses, q_masses, strict=True)
        if p_mass > 0 and q_mass == 0
    )
    zero_p = tuple(
        identifier
        for identifier, p_mass, q_mass in zip(identifiers, p_masses, q_masses, strict=True)
        if q_mass > 0 and p_mass == 0
    )
    if measured.zero_q_ids != zero_q or measured.zero_p_ids != zero_p:
        return False
    if not _close(measured.entropy_p, _entropy(p_masses)):
        return False
    if not _close(measured.entropy_q, _entropy(q_masses)):
        return False
    if not _bounded(measured.entropy_p, len(identifiers)) or not _bounded(measured.entropy_q, len(identifiers)):
        return False
    if not _divergence_holds(measured.cross_entropy, zero_q, _cross(p_masses, q_masses)):
        return False
    if not _divergence_holds(measured.forward_kl, zero_q, _kl(p_masses, q_masses)):
        return False
    if not _divergence_holds(measured.reverse_kl, zero_p, _kl(q_masses, p_masses)):
        return False
    target_mass = q_masses[identifiers.index(measured.target_id)]
    expected_nll = None if target_mass == 0 else _clean(-math.log(target_mass / _UNIT))
    nll_ids = () if target_mass > 0 else (measured.target_id,)
    if not _divergence_holds(measured.target_nll, nll_ids, expected_nll):
        return False
    if (
        measured.cross_entropy is not None
        and measured.forward_kl is not None
        and not _close(measured.cross_entropy, measured.entropy_p + measured.forward_kl)
    ):
        return False
    if measured.forward_kl is not None and not _bounded(measured.forward_kl, None):
        return False
    if measured.reverse_kl is not None and not _bounded(measured.reverse_kl, None):
        return False
    outputs = {item.output_id: item for item in measured.outputs}
    return _tables_hold(outputs, identifiers, p_masses, q_masses, measured)


def _entropy(masses: tuple[int, ...]) -> float:
    total = 0.0
    for mass in masses:
        if mass == 0:
            continue
        probability = mass / _UNIT
        total -= probability * math.log(probability)
    return _clean(total)


def _cross(weights: tuple[int, ...], support: tuple[int, ...]) -> float | None:
    if any(weight > 0 and mass == 0 for weight, mass in zip(weights, support, strict=True)):
        return None
    total = 0.0
    for weight, mass in zip(weights, support, strict=True):
        if weight == 0:
            continue
        total -= (weight / _UNIT) * math.log(mass / _UNIT)
    return _clean(total)


def _kl(weights: tuple[int, ...], support: tuple[int, ...]) -> float | None:
    if any(weight > 0 and mass == 0 for weight, mass in zip(weights, support, strict=True)):
        return None
    total = 0.0
    for weight, mass in zip(weights, support, strict=True):
        if weight == 0:
            continue
        total += (weight / _UNIT) * math.log((weight / _UNIT) / (mass / _UNIT))
    return _clean(total)


def _clean(value: float) -> float:
    if value == 0.0:
        return 0.0
    return value


def _close(reported: float, expected: float) -> bool:
    return math.isclose(
        reported,
        expected,
        rel_tol=COMPARISON_TOLERANCE,
        abs_tol=COMPARISON_TOLERANCE,
    )


def _bounded(value: float, count: int | None) -> bool:
    if value < 0.0 and not _close(value, 0.0):
        return False
    if count is None:
        return True
    upper = math.log(count)
    return value <= upper or _close(value, upper)


def _divergence_holds(
    reported: float | None,
    support: tuple[int, ...],
    expected: float | None,
) -> bool:
    if support:
        return reported is None and expected is None
    return reported is not None and expected is not None and _close(reported, expected)


def _tables_hold(
    outputs: dict[str, OutputValue],
    identifiers: tuple[int, ...],
    p_masses: tuple[int, ...],
    q_masses: tuple[int, ...],
    measured: InformationMeasures,
) -> bool:
    classes = outputs["classes"].table
    target = outputs["target_id"].scalar
    if classes is None or target is None or target.value != measured.target_id:
        return False
    for index, (identifier, p_mass, q_mass) in enumerate(
        zip(identifiers, p_masses, q_masses, strict=True)
    ):
        row = classes.rows[index]
        if tuple(cell.value for cell in row) != (index, identifier, p_mass, q_mass):
            return False
    if len(classes.rows) != len(identifiers):
        return False
    target_mass = q_masses[identifiers.index(measured.target_id)]
    nll_reason = None if target_mass > 0 else f"{_ZERO_TARGET}:{measured.target_id}"
    zero_q = None if not measured.zero_q_ids else _support(_ZERO_Q, measured.zero_q_ids)
    zero_p = None if not measured.zero_p_ids else _support(_ZERO_P, measured.zero_p_ids)
    expected = (
        ("entropy_p", measured.entropy_p, None),
        ("entropy_q", measured.entropy_q, None),
        ("cross_entropy", measured.cross_entropy, zero_q),
        ("forward_kl", measured.forward_kl, zero_q),
        ("reverse_kl", measured.reverse_kl, zero_p),
        ("target_nll", measured.target_nll, nll_reason),
    )
    for output_id, value, reason in expected:
        cell = _cell(outputs[output_id])
        if cell is None or not _cell_matches(cell, value, reason):
            return False
    return True


def _support(cause: str, identifiers: tuple[int, ...]) -> str:
    shown = ",".join(str(item) for item in identifiers)
    return f"{cause}:{shown}"


def _cell(output: OutputValue) -> ScalarValue | None:
    if output.table is None or len(output.table.rows) != 1:
        return None
    return output.table.rows[0][0]


def _cell_matches(cell: ScalarValue, value: float | None, reason: str | None) -> bool:
    if reason is None:
        return (
            cell.state == "finite"
            and cell.reason_code is None
            and type(cell.value) is float
            and value is not None
            and cell.value == value
        )
    return cell.state == "positive_infinity" and cell.value is None and cell.reason_code == reason
