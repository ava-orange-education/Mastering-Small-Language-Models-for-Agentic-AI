"""Thin Mode A handler for synthetic registry lineage."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import LINEAGE_EXPERIMENT_ID
from utm_lab.estimates.registry_lineage import (
    RegistryLineage,
    _Lineage,
    estimate_registry_lineage,
    evaluate_registry_lineage,
    lineage_evidence,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = ("artifact_count", "edge_count", "ancestor_count")
_SUMMARY = "topological order, direct parents, and transitive ancestors hold"
_FAIL = "the registry lineage failed validation"


class RegistryLineageHandler:
    """Order one synthetic registry graph and check its ancestor closure."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_registry_lineage(parameters)
        measured = evaluate_registry_lineage(parameters)
        return HandlerResult(
            outputs=estimate.outputs,
            checks=_passed_checks(estimate, measured),
        )


def _passed_checks(estimate: RegistryLineage, measured: _Lineage) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate, measured)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != LINEAGE_EXPERIMENT_ID:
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


def _properties_hold(estimate: RegistryLineage, measured: _Lineage) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if lineage_evidence(measured) != estimate.evidence:
        return False
    if measured.order != estimate.order or measured.direct_parents != estimate.direct_parents:
        return False
    if measured.ancestors != estimate.ancestors:
        return False
    if measured.artifact_count != estimate.artifact_count or measured.edge_count != estimate.edge_count:
        return False
    if measured.ancestor_count != estimate.ancestor_count:
        return False
    return _outputs_match(estimate)


def _outputs_match(estimate: RegistryLineage) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    return (
        _count(outputs["artifact_count"].scalar, estimate.artifact_count)
        and _count(outputs["edge_count"].scalar, estimate.edge_count)
        and _count(outputs["ancestor_count"].scalar, estimate.ancestor_count)
    )


def _count(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
