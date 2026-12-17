"""Thin Mode A handler for full versus top-k bucketed KL."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import BUCKET_EXPERIMENT_ID
from utm_lab.estimates.topk_bucketed_kl import (
    BucketedKlResult,
    _log_softmax,
    _logsumexp,
    _mass_term,
    _pair_kl,
    _selection,
    _snap,
    estimate_topk_bucketed_kl,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_TOLERANCE = 1e-12
_REQUIRED_OUTPUTS = (
    "k",
    "vocab_size",
    "residual_present",
    "full_kl",
    "bucketed_kl",
    "kl_difference",
    "retained",
    "residual",
)


class TopkBucketedKlHandler:
    """Compare full and bucketed KL and check the retained IDs."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_topk_bucketed_kl(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: BucketedKlResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "retained IDs, deterministic selection, probability mass, residual semantics, "
        "finite KL, and the full-minus-bucketed difference hold"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != BUCKET_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the bucketed KL outputs failed validation",
                    reason=None if complete else "the bucketed KL outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: BucketedKlResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    vocab = len(estimate.teacher_vocab)
    if estimate.teacher_vocab != estimate.student_vocab or not 1 <= estimate.k <= vocab:
        return False
    retained = _selection(estimate.teacher_logits, estimate.k)
    if estimate.retained_ids != tuple(estimate.teacher_vocab[index] for index in retained):
        return False
    log_p = _log_softmax(tuple(item / estimate.temperature for item in estimate.teacher_logits))
    log_q = _log_softmax(tuple(item / estimate.temperature for item in estimate.student_logits))
    if not _probabilities_match(estimate, retained, log_p, log_q):
        return False
    omitted = tuple(index for index in range(vocab) if index not in set(retained))
    full = _snap(_pair_kl(log_p, log_q))
    bucketed = _pair_kl(
        tuple(log_p[index] for index in retained),
        tuple(log_q[index] for index in retained),
    )
    if omitted:
        if estimate.residual_present != 1:
            return False
        log_p_other = _logsumexp(tuple(log_p[index] for index in omitted))
        log_q_other = _logsumexp(tuple(log_q[index] for index in omitted))
        bucketed += _mass_term(log_p_other, log_q_other)
        if not _close(estimate.residual_teacher or 0.0, math.exp(log_p_other)):
            return False
        if not _close(estimate.residual_student or 0.0, math.exp(log_q_other)):
            return False
    elif estimate.residual_present != 0 or estimate.residual_teacher is not None:
        return False
    bucketed = _snap(bucketed)
    difference = _snap(full - bucketed)
    values = (estimate.full_kl, estimate.bucketed_kl, estimate.kl_difference, full, bucketed, difference)
    if any(not math.isfinite(value) for value in values):
        return False
    if not _mass_holds(estimate):
        return False
    return (
        _close(estimate.full_kl, full)
        and _close(estimate.bucketed_kl, bucketed)
        and _close(estimate.kl_difference, difference)
        and _close(estimate.kl_difference, estimate.full_kl - estimate.bucketed_kl)
        and estimate.bucketed_kl <= estimate.full_kl + _TOLERANCE
        and _outputs_match(estimate)
    )


def _probabilities_match(
    estimate: BucketedKlResult,
    retained: tuple[int, ...],
    log_p: tuple[float, ...],
    log_q: tuple[float, ...],
) -> bool:
    if len(estimate.retained_teacher) != len(retained) or len(estimate.retained_student) != len(retained):
        return False
    for index, teacher, student in zip(retained, estimate.retained_teacher, estimate.retained_student, strict=True):
        if not _close(teacher, math.exp(log_p[index])) or not _close(student, math.exp(log_q[index])):
            return False
    return True


def _mass_holds(estimate: BucketedKlResult) -> bool:
    teacher = math.fsum(estimate.retained_teacher)
    student = math.fsum(estimate.retained_student)
    if estimate.residual_present == 1:
        if estimate.residual_teacher is None or estimate.residual_student is None:
            return False
        teacher += estimate.residual_teacher
        student += estimate.residual_student
    return _close(teacher, 1.0) and _close(student, 1.0)


def _outputs_match(estimate: BucketedKlResult) -> bool:
    outputs = {output.output_id: output for output in estimate.outputs}
    expected = {
        "k": estimate.k,
        "vocab_size": len(estimate.teacher_vocab),
        "residual_present": estimate.residual_present,
        "full_kl": estimate.full_kl,
        "bucketed_kl": estimate.bucketed_kl,
        "kl_difference": estimate.kl_difference,
    }
    for output_id, value in expected.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.value != value:
            return False
    retained = outputs["retained"].table
    if retained is None or len(retained.rows) != len(estimate.retained_ids):
        return False
    for index, row in enumerate(retained.rows):
        if row[0].value != index or row[1].value != estimate.retained_ids[index]:
            return False
        if row[2].value != estimate.retained_teacher[index] or row[3].value != estimate.retained_student[index]:
            return False
    residual = outputs["residual"].table
    if residual is None:
        return False
    if estimate.residual_present == 0:
        return len(residual.rows) == 0
    if len(residual.rows) != 1:
        return False
    return (
        residual.rows[0][0].value == estimate.residual_teacher
        and residual.rows[0][1].value == estimate.residual_student
    )


def _close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)
