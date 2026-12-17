"""Thin Mode A handler for basis-image and probe reconstructions."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import LINEAR_EXPERIMENT_ID
from utm_lab.estimates.linear_map_basis_and_probes import (
    LinearMap,
    estimate_linear_map,
    evaluate_linear_map,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED = (
    "input_rows",
    "input_cols",
    "weight_rows",
    "weight_cols",
    "output_rows",
    "output_cols",
    "agreement",
    "basis_images",
    "probes",
    "basis_output",
    "probe_output",
)
_SUMMARY = "both exact reconstructions and the ordered images agree"
_FAIL = "the linear map basis and probes failed validation"


class LinearMapHandler:
    """Reconstruct one map from basis images and from probes."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_linear_map(parameters)
        measured = evaluate_linear_map(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, measured))


def _passed_checks(estimate: LinearMap, measured: LinearMap) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != LINEAR_EXPERIMENT_ID:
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


def _properties_hold(estimate: LinearMap, measured: LinearMap) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED):
        return False
    if estimate != measured or measured.agreement != 1:
        return False
    if measured.basis_output != measured.probe_output:
        return False
    images = measured.weights
    probes = tuple(
        tuple(row[column] for row in measured.weights)
        for column in range(len(measured.weights[0]))
    )
    if measured.basis_images != images or measured.probes != probes:
        return False
    if measured.input_cols != measured.weight_rows or measured.output_cols != measured.weight_cols:
        return False
    basis = _images(measured.inputs, images)
    probed = _probes(measured.inputs, probes)
    return measured.basis_output == basis and measured.probe_output == probed


def _images(
    inputs: tuple[tuple[int, ...], ...],
    images: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    width = len(images[0])
    return tuple(
        tuple(
            sum(row[index] * image[column] for index, image in enumerate(images))
            for column in range(width)
        )
        for row in inputs
    )


def _probes(
    inputs: tuple[tuple[int, ...], ...],
    probes: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(sum(left * right for left, right in zip(row, probe, strict=True)) for probe in probes)
        for row in inputs
    )
