"""Thin Mode A handler for the rectangular matrix product."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import PRODUCT_EXPERIMENT_ID
from utm_lab.estimates.rectangular_matrix_product import (
    RectangularProduct,
    estimate_rectangular_product,
    evaluate_rectangular_product,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "left_rows",
    "left_cols",
    "right_rows",
    "right_cols",
    "contraction",
    "output_rows",
    "output_cols",
    "multiplication_count",
    "addition_count",
    "product_entries",
    "scalar_products",
)
_SUMMARY = "the exact product and direct operation counts hold"
_FAIL = "the rectangular matrix product failed validation"


class RectangularProductHandler:
    """Multiply one compatible pair and keep every scalar product."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_rectangular_product(parameters)
        measured = evaluate_rectangular_product(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(
    estimate: RectangularProduct,
    measured: RectangularProduct,
) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != PRODUCT_EXPERIMENT_ID:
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


def _properties_hold(estimate: RectangularProduct, measured: RectangularProduct) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    rows = len(measured.left)
    shared = len(measured.left[0])
    columns = len(measured.right[0])
    if measured.right_rows != shared or measured.contraction != shared:
        return False
    if measured.output_rows != rows or measured.output_cols != columns:
        return False
    if measured.multiplication_count != rows * shared * columns:
        return False
    if measured.addition_count != rows * columns * (shared - 1):
        return False
    expected_product, expected_terms = _direct(measured.left, measured.right)
    return measured.product == expected_product and measured.terms == expected_terms


def _direct(
    left: tuple[tuple[int, ...], ...],
    right: tuple[tuple[int, ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, int, int, int], ...]]:
    rows: list[tuple[int, ...]] = []
    terms: list[tuple[int, int, int, int]] = []
    for i, left_row in enumerate(left):
        cells: list[int] = []
        for j in range(len(right[0])):
            factors = [left_row[t] * right[t][j] for t in range(len(right))]
            cells.append(sum(factors))
            terms.extend((i, j, t, factor) for t, factor in enumerate(factors))
        rows.append(tuple(cells))
    return tuple(rows), tuple(terms)
