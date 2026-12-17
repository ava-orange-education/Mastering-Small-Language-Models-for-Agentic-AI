"""Thin Mode A handler for the raw QKV shape ledger."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import LEDGER_EXPERIMENT_ID
from utm_lab.estimates.qkv_projection_shape_ledger import (
    QkvLedger,
    estimate_qkv_ledger,
    evaluate_qkv_ledger,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "shape_ledger",
    "query",
    "key",
    "value",
    "scores",
    "query_first_column",
    "key_first_column",
    "value_first_column",
)
_SUMMARY = "the shapes, first columns, and raw scores hold"
_FAIL = "the QKV projection shape ledger failed validation"


class QkvLedgerHandler:
    """Project one token batch and keep the raw score matrix."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_qkv_ledger(parameters)
        measured = evaluate_qkv_ledger(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: QkvLedger, measured: QkvLedger) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != LEDGER_EXPERIMENT_ID:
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


def _properties_hold(estimate: QkvLedger, measured: QkvLedger) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured or len(measured.shapes) != 8:
        return False
    query = _product(measured.inputs, measured.query_weights)
    key = _product(measured.inputs, measured.key_weights)
    value = _product(measured.inputs, measured.value_weights)
    if measured.query != query or measured.key != key or measured.value != value:
        return False
    if measured.scores != _scores(query, key):
        return False
    expected = (
        (len(measured.inputs), len(measured.inputs[0])),
        (len(measured.query_weights), len(measured.query_weights[0])),
        (len(measured.key_weights), len(measured.key_weights[0])),
        (len(measured.value_weights), len(measured.value_weights[0])),
        (len(query), len(query[0])),
        (len(key), len(key[0])),
        (len(value), len(value[0])),
        (len(query), len(key)),
    )
    if measured.shapes != expected:
        return False
    return (
        _first_column(measured.inputs, measured.query_weights, query)
        and _first_column(measured.inputs, measured.key_weights, key)
        and _first_column(measured.inputs, measured.value_weights, value)
    )


def _product(
    left: tuple[tuple[int, ...], ...],
    right: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            sum(left_row[index] * right[index][column] for index in range(len(right)))
            for column in range(len(right[0]))
        )
        for left_row in left
    )


def _scores(
    query: tuple[tuple[int, ...], ...],
    key: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            sum(left * right for left, right in zip(query_row, key_row, strict=True))
            for key_row in key
        )
        for query_row in query
    )


def _first_column(
    inputs: tuple[tuple[int, ...], ...],
    weights: tuple[tuple[int, ...], ...],
    projected: tuple[tuple[int, ...], ...],
) -> bool:
    for token, row in enumerate(inputs):
        factors = [row[index] * weights[index][0] for index in range(len(row))]
        if sum(factors) != projected[token][0]:
            return False
    return True
