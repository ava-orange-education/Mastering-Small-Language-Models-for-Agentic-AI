"""Thin Mode A handler for temperature-scaled distillation loss."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import DISTILLATION_EXPERIMENT_ID
from utm_lab.estimates.temperature_scaled_distillation import (
    DistillationResult,
    _active_terms,
    _nonnegative,
    estimate_temperature_scaled_distillation,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_TOLERANCE = 1e-12
_REQUIRED_OUTPUTS = (
    "active_count",
    "mean_kl",
    "kd",
    "mean_ce",
    "total",
    "teacher_vocab",
    "student_vocab",
    "mask",
)


class TemperatureScaledDistillationHandler:
    """Reduce active distillation losses and check the mixture identity."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_temperature_scaled_distillation(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: DistillationResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "active count, finite losses, reduction consistency, temperature scaling, "
        "and the weighted total hold"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != DISTILLATION_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the distillation outputs failed validation",
                    reason=None if complete else "the distillation outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: DistillationResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    active = sum(1 for bit in estimate.mask if bit)
    if estimate.active_count != active or active < 1:
        return False
    if estimate.teacher_vocab != estimate.student_vocab:
        return False
    kl_values, ce_values = _active_terms(
        estimate.teacher_logits,
        estimate.student_logits,
        estimate.teacher_vocab,
        estimate.targets,
        estimate.mask,
        estimate.temperature,
    )
    if len(kl_values) != active:
        return False
    mean_kl = _nonnegative(math.fsum(kl_values) / active)
    mean_ce = _nonnegative(math.fsum(ce_values) / active)
    kd = _nonnegative(estimate.temperature * estimate.temperature * mean_kl)
    total = _nonnegative(estimate.alpha * mean_ce + (1.0 - estimate.alpha) * kd)
    values = (estimate.mean_kl, estimate.kd, estimate.mean_ce, estimate.total, mean_kl, kd, mean_ce, total)
    if any(not math.isfinite(value) for value in values):
        return False
    return (
        _close(estimate.mean_kl, mean_kl)
        and _close(estimate.kd, kd)
        and _close(estimate.mean_ce, mean_ce)
        and _close(estimate.total, total)
        and _close(estimate.kd, estimate.temperature * estimate.temperature * estimate.mean_kl)
        and _close(
            estimate.total,
            estimate.alpha * estimate.mean_ce + (1.0 - estimate.alpha) * estimate.kd,
        )
        and _outputs_match(estimate)
    )


def _outputs_match(estimate: DistillationResult) -> bool:
    outputs = {output.output_id: output for output in estimate.outputs}
    expected = {
        "active_count": estimate.active_count,
        "mean_kl": estimate.mean_kl,
        "kd": estimate.kd,
        "mean_ce": estimate.mean_ce,
        "total": estimate.total,
    }
    for output_id, value in expected.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.value != value or scalar.unit not in {"count", "nat"}:
            return False
    if not _ids_match(outputs["teacher_vocab"].table, estimate.teacher_vocab):
        return False
    if not _ids_match(outputs["student_vocab"].table, estimate.student_vocab):
        return False
    table = outputs["mask"].table
    if table is None or len(table.rows) != len(estimate.mask):
        return False
    for index, (row, bit) in enumerate(zip(table.rows, estimate.mask, strict=True)):
        if row[0].value != index or row[1].value != (1 if bit else 0):
            return False
    return True


def _ids_match(table: object, vocab: tuple[int, ...]) -> bool:
    if table is None or not hasattr(table, "rows") or len(table.rows) != len(vocab):
        return False
    for index, (row, token) in enumerate(zip(table.rows, vocab, strict=True)):
        if row[0].value != index or row[1].value != token:
            return False
    return True


def _close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)
