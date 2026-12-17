"""Thin Mode A handler for temperature softmax and greedy selection."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.units import SOFTMAX_EXPERIMENT_ID
from utm_lab.estimates.temperature_softmax_and_greedy import (
    COMPARISON_TOLERANCE,
    TemperatureSoftmax,
    estimate_temperature_softmax,
    evaluate_temperature_softmax,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "logits",
    "temperature",
    "probabilities",
    "log_probabilities",
    "argmax_ids",
    "greedy_id",
    "underflow_ids",
)
_SUMMARY = "the normalized probabilities and greedy selection hold"
_FAIL = "the temperature softmax and greedy selection failed validation"


class TemperatureSoftmaxHandler:
    """Normalize one logit row and keep the first declared maximum."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_temperature_softmax(parameters)
        measured = evaluate_temperature_softmax(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: TemperatureSoftmax,
    measured: TemperatureSoftmax,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != SOFTMAX_EXPERIMENT_ID:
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


def _properties_hold(estimate: TemperatureSoftmax, measured: TemperatureSoftmax) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    identifiers = measured.vocabulary_ids
    logits = measured.logits
    probabilities = measured.probabilities
    log_probabilities = measured.log_probabilities
    if len(identifiers) != len(logits) or len(identifiers) != len(probabilities):
        return False
    if len(identifiers) != len(log_probabilities):
        return False
    if measured.temperature != measured.temperature_milli / 1000:
        return False
    if not _finite_rows(probabilities, log_probabilities):
        return False
    if not _close(math.fsum(probabilities), 1.0):
        return False
    if not _gaps_hold(logits, log_probabilities, measured.temperature):
        return False
    if not _exponentials_hold(probabilities, log_probabilities):
        return False
    peak = max(logits)
    argmax_ids = tuple(
        identifier for identifier, logit in zip(identifiers, logits, strict=True) if logit == peak
    )
    underflow_ids = tuple(
        identifier
        for identifier, probability in zip(identifiers, probabilities, strict=True)
        if probability == 0.0
    )
    if measured.argmax_ids != argmax_ids or measured.greedy_id != argmax_ids[0]:
        return False
    if measured.underflow_ids != underflow_ids:
        return False
    outputs = {item.output_id: item for item in measured.outputs}
    return _tables_hold(outputs, identifiers, logits, measured)


def _finite_rows(probabilities: tuple[float, ...], log_probabilities: tuple[float, ...]) -> bool:
    for probability, log_probability in zip(probabilities, log_probabilities, strict=True):
        if not math.isfinite(probability) or not math.isfinite(log_probability):
            return False
    return True


def _gaps_hold(logits: tuple[int, ...], log_probabilities: tuple[float, ...], temperature: float) -> bool:
    for left in range(len(logits)):
        for right in range(left + 1, len(logits)):
            gap = log_probabilities[left] - log_probabilities[right]
            expected = (logits[left] - logits[right]) / temperature
            if not _close(gap, expected):
                return False
    return True


def _exponentials_hold(probabilities: tuple[float, ...], log_probabilities: tuple[float, ...]) -> bool:
    for probability, log_probability in zip(probabilities, log_probabilities, strict=True):
        if not _close(probability, math.exp(log_probability)):
            return False
    return True


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=COMPARISON_TOLERANCE, abs_tol=COMPARISON_TOLERANCE)


def _tables_hold(
    outputs: dict[str, OutputValue],
    identifiers: tuple[int, ...],
    logits: tuple[int, ...],
    measured: TemperatureSoftmax,
) -> bool:
    logit_rows = outputs["logits"].table
    temperature = outputs["temperature"].scalar
    probability_rows = outputs["probabilities"].table
    log_rows = outputs["log_probabilities"].table
    argmax_rows = outputs["argmax_ids"].table
    greedy = outputs["greedy_id"].scalar
    underflow_rows = outputs["underflow_ids"].table
    if (
        logit_rows is None
        or temperature is None
        or probability_rows is None
        or log_rows is None
        or argmax_rows is None
        or greedy is None
        or underflow_rows is None
    ):
        return False
    if temperature.value != measured.temperature or greedy.value != measured.greedy_id:
        return False
    for index, (identifier, logit, probability, log_probability) in enumerate(
        zip(identifiers, logits, measured.probabilities, measured.log_probabilities, strict=True)
    ):
        if tuple(cell.value for cell in logit_rows.rows[index]) != (index, identifier, logit):
            return False
        if tuple(cell.value for cell in probability_rows.rows[index]) != (index, identifier, probability):
            return False
        if tuple(cell.value for cell in log_rows.rows[index]) != (index, identifier, log_probability):
            return False
    for index, identifier in enumerate(measured.argmax_ids):
        if tuple(cell.value for cell in argmax_rows.rows[index]) != (index, identifier):
            return False
    if len(argmax_rows.rows) != len(measured.argmax_ids):
        return False
    for index, identifier in enumerate(measured.underflow_ids):
        if tuple(cell.value for cell in underflow_rows.rows[index]) != (index, identifier):
            return False
    return len(underflow_rows.rows) == len(measured.underflow_ids)
