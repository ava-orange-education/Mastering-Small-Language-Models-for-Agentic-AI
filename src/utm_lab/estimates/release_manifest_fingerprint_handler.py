"""Thin Mode A handler for a synthetic release-manifest fingerprint."""

import hashlib

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import MANIFEST_EXPERIMENT_ID
from utm_lab.estimates.release_manifest_fingerprint import (
    ReleaseManifestFingerprint,
    canonical_manifest_bytes,
    estimate_release_manifest,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = ("schema_version", "byte_count")
_SUMMARY = "canonical component order, payload byte count, and the SHA-256 fingerprint hold"
_FAIL = "the release manifest fingerprint failed validation"


class ReleaseManifestHandler:
    """Fingerprint one synthetic manifest and check the canonical digest."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_release_manifest(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: ReleaseManifestFingerprint) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != MANIFEST_EXPERIMENT_ID:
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
                    evidence_reference=estimate.fingerprint if complete else None,
                    reason=None if complete else _FAIL,
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: ReleaseManifestFingerprint) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    payload = canonical_manifest_bytes(estimate.model_dump())
    digest = hashlib.sha256(payload).hexdigest()
    if estimate.schema_version != 1 or estimate.byte_count != len(payload):
        return False
    if estimate.fingerprint != digest or estimate.component_count != 6:
        return False
    return _outputs_match(estimate)


def _outputs_match(estimate: ReleaseManifestFingerprint) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    return _count(outputs["schema_version"].scalar, estimate.schema_version) and _count(
        outputs["byte_count"].scalar,
        estimate.byte_count,
    )


def _count(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
