"""Thin Mode A handler for the image and kernel of a row-vector map."""

from fractions import Fraction

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import IMAGE_EXPERIMENT_ID
from utm_lab.estimates.linear_map_image_and_kernel import (
    ImageKernel,
    estimate_image_kernel,
    evaluate_image_kernel,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "input_dimension",
    "output_dimension",
    "rank",
    "nullity",
    "injective",
    "surjective",
    "bijective",
    "image_basis",
    "kernel_basis",
)
_SUMMARY = "the rank, nullity, and both rational bases hold"
_FAIL = "the linear map image and kernel failed validation"


class ImageKernelHandler:
    """Eliminate one matrix and keep the image and kernel bases."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_image_kernel(parameters)
        measured = evaluate_image_kernel(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: ImageKernel, measured: ImageKernel) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != IMAGE_EXPERIMENT_ID:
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


def _properties_hold(estimate: ImageKernel, measured: ImageKernel) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured:
        return False
    if measured.rank + measured.nullity != measured.input_dimension:
        return False
    if measured.injective != (1 if measured.rank == measured.input_dimension else 0):
        return False
    if measured.surjective != (1 if measured.rank == measured.output_dimension else 0):
        return False
    if measured.bijective != (1 if measured.injective and measured.surjective else 0):
        return False
    if len(measured.image_basis) != measured.rank or len(measured.kernel_basis) != measured.nullity:
        return False
    if not _image_rows(measured) or not _fractions_reduced(measured):
        return False
    if not _free_pattern(measured) or not _kernel_is_zero(measured):
        return False
    return measured.pivot_columns == tuple(sorted(measured.pivot_columns))


def _image_rows(measured: ImageKernel) -> bool:
    if len(measured.pivot_columns) != len(measured.image_basis):
        return False
    width = measured.output_dimension
    for pivot, vector in zip(measured.pivot_columns, measured.image_basis, strict=True):
        expected = tuple((measured.weights[pivot][coordinate], 1) for coordinate in range(width))
        if vector != expected:
            return False
    return True


def _fractions_reduced(measured: ImageKernel) -> bool:
    from math import gcd

    for basis in (measured.image_basis, measured.kernel_basis):
        for vector in basis:
            for numerator, denominator in vector:
                if denominator <= 0 or gcd(abs(numerator), denominator) != 1:
                    return False
    return True


def _free_pattern(measured: ImageKernel) -> bool:
    if measured.free_columns != tuple(
        column
        for column in range(measured.input_dimension)
        if column not in set(measured.pivot_columns)
    ):
        return False
    pivots = set(measured.pivot_columns)
    for vector, free in zip(measured.kernel_basis, measured.free_columns, strict=True):
        for coordinate, (numerator, denominator) in enumerate(vector):
            if coordinate == free and (numerator, denominator) != (1, 1):
                return False
            if coordinate not in pivots and coordinate != free and (numerator, denominator) != (0, 1):
                return False
    return True


def _kernel_is_zero(measured: ImageKernel) -> bool:
    width = measured.output_dimension
    for vector in measured.kernel_basis:
        for column in range(width):
            total = Fraction(0)
            for row, (numerator, denominator) in enumerate(vector):
                total += Fraction(numerator, denominator) * measured.weights[row][column]
            if total != 0:
                return False
    return True
