"""Thin Mode A handler for a supplied joint distribution."""

from fractions import Fraction

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.units import JOINT_EXPERIMENT_ID
from utm_lab.estimates.joint_marginal_and_conditional_mass import (
    JointMass,
    estimate_joint_mass,
    evaluate_joint_mass,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "joint",
    "x_marginals",
    "y_marginals",
    "conditional_rows",
    "conditional_terms",
)
_SUMMARY = "the aligned joint, marginals, and conditional rows hold"
_FAIL = "the joint marginal and conditional mass failed validation"
_UNIT = 10_000
_ZERO = "zero_x_marginal"


class JointMarginalHandler:
    """Read one supplied joint without assuming independence."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_joint_mass(parameters)
        measured = evaluate_joint_mass(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: JointMass, measured: JointMass) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != JOINT_EXPERIMENT_ID:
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


def _properties_hold(estimate: JointMass, measured: JointMass) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    x_ids = measured.x_ids
    y_ids = measured.y_ids
    joint = measured.joint_masses_bps
    if len(joint) != len(x_ids) or len(measured.conditional_rows) != len(x_ids):
        return False
    if any(len(row) != len(y_ids) for row in joint):
        return False
    x_marginals = tuple(sum(row) for row in joint)
    y_marginals = tuple(sum(row[column] for row in joint) for column in range(len(y_ids)))
    if measured.x_marginals_bps != x_marginals or measured.y_marginals_bps != y_marginals:
        return False
    if sum(x_marginals) != _UNIT or sum(y_marginals) != _UNIT:
        return False
    if not _conditionals_hold(joint, y_ids, x_marginals, measured.conditional_rows):
        return False
    outputs = {output.output_id: output for output in measured.outputs}
    return _tables_hold(outputs, x_ids, y_ids, joint, x_marginals, y_marginals, measured.conditional_rows)


def _conditionals_hold(
    joint: tuple[tuple[int, ...], ...],
    y_ids: tuple[int, ...],
    x_marginals: tuple[int, ...],
    rows: tuple[tuple[tuple[int, int], ...] | None, ...],
) -> bool:
    for index, mass in enumerate(x_marginals):
        row = rows[index]
        if mass == 0:
            if row is not None or sum(joint[index]) != 0:
                return False
            continue
        if row is None or len(row) != len(y_ids):
            return False
        total = Fraction(0)
        for column, (numerator, denominator) in enumerate(row):
            expected = Fraction(joint[index][column], mass)
            if numerator != expected.numerator or denominator != expected.denominator:
                return False
            if Fraction(numerator, denominator) * mass != joint[index][column]:
                return False
            total += Fraction(numerator, denominator)
        if total != 1:
            return False
    return True


def _tables_hold(
    outputs: dict[str, OutputValue],
    x_ids: tuple[int, ...],
    y_ids: tuple[int, ...],
    joint: tuple[tuple[int, ...], ...],
    x_marginals: tuple[int, ...],
    y_marginals: tuple[int, ...],
    rows: tuple[tuple[tuple[int, int], ...] | None, ...],
) -> bool:
    joint_rows = outputs["joint"].table
    marginal_x = outputs["x_marginals"].table
    marginal_y = outputs["y_marginals"].table
    status = outputs["conditional_rows"].table
    terms = outputs["conditional_terms"].table
    if joint_rows is None or marginal_x is None or marginal_y is None or status is None or terms is None:
        return False
    cursor = 0
    for x_index, x_id in enumerate(x_ids):
        for y_index, y_id in enumerate(y_ids):
            record = joint_rows.rows[cursor]
            expected = (x_index, x_id, y_index, y_id, joint[x_index][y_index])
            if tuple(cell.value for cell in record) != expected:
                return False
            cursor += 1
    if cursor != len(joint_rows.rows):
        return False
    for index, (identifier, mass) in enumerate(zip(x_ids, x_marginals, strict=True)):
        if tuple(cell.value for cell in marginal_x.rows[index]) != (index, identifier, mass):
            return False
    for index, (identifier, mass) in enumerate(zip(y_ids, y_marginals, strict=True)):
        if tuple(cell.value for cell in marginal_y.rows[index]) != (index, identifier, mass):
            return False
    if len(status.rows) != len(x_ids):
        return False
    term_cursor = 0
    for index, (x_id, row) in enumerate(zip(x_ids, rows, strict=True)):
        state = status.rows[index][2]
        if tuple(cell.value for cell in status.rows[index][:2]) != (index, x_id):
            return False
        if row is None:
            if state.state != "unavailable" or state.reason_code != _ZERO or state.value is not None:
                return False
            continue
        if state.state != "finite" or state.value != 1:
            return False
        for y_index, ((numerator, denominator), y_id) in enumerate(zip(row, y_ids, strict=True)):
            term = terms.rows[term_cursor]
            expected = (index, x_id, y_index, y_id, numerator, denominator)
            if tuple(cell.value for cell in term) != expected:
                return False
            term_cursor += 1
    return term_cursor == len(terms.rows)
