"""Packaged catalog, coordinator, replay, and export for image and kernel."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appb.linear_map_image_and_kernel"
_EVIDENCE = "3|2|2|1|0|1|0|2/1,-1/1;0/1,3/1|-2/1,-1/1,1/1"
_FRACTION = "2|1|1|1|0|1|0|2/1|-1/2,1/1"


def _request(action_id: str, weights: list[list[int]]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"weights": weights},
    )


def _scalar(run: object, output_id: str) -> int:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite" and type(scalar.value) is int
    return scalar.value


def test_ra_image_kernel_discovery_and_a_bad_matrix_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_B")
    assert appendix.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", [[101]]))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.image_kernel_handler.calls == 0
    assert application.linear_handler.calls == 0
    assert application.matrix_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_image_kernel_replay_exports_exact_rationals() -> None:
    application = compose()
    weights = [[2, -1], [0, 3], [4, 1]]
    primary = application.coordinator.submit("session-a", _request("primary", weights))
    assert weights == [[2, -1], [0, 3], [4, 1]]
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "rank") == 2
    assert _scalar(primary, "nullity") == 1
    assert _scalar(primary, "surjective") == 1
    assert _scalar(primary, "injective") == 0
    kernel = {item.output_id: item for item in primary.result.outputs}["kernel_basis"].table
    pairs = [(row[2].value, row[3].value) for row in kernel.rows]
    assert pairs == [(-2, 1), (-1, 1), (1, 1)]
    assert application.image_kernel_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", weights))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.image_kernel_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "linear_map_image_and_kernel"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(473, 476), (473, 476)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AB-M03", "AB-M04"]
    text = " ".join(provenance.limitations)
    assert "AB-M03" in text and "AB-M04" in text and "473" in text and "476" in text
    assert "474" in text and "rational" in text and "supplementary" in text
    assert "Rank is 2. Nullity is 1." in text
    assert "Image basis is 2/1,-1/1;0/1,3/1." in text
    assert "Kernel basis is -2/1,-1/1,1/1." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appb.linear_map_image_and_kernel_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/image-kernel.json")
    assert _finite(exported)
    assert '"state":"unavailable"' not in exported
    fraction = application.coordinator.submit("session-a", _request("fraction", [[2], [1]]))
    fraction_text = _export(application, fraction.run_id, "exports/session-a/fraction-kernel.json")
    assert _FRACTION in fraction_text
    assert "-0.5" not in fraction_text
    zero = application.coordinator.submit("session-a", _request("zero", [[0, 0], [0, 0]]))
    zero_text = _export(application, zero.run_id, "exports/session-a/zero-kernel.json")
    image = _output(zero_text, "image_basis").table
    assert image.total_count == 0 and image.rows == ()
    assert '"state":"unavailable"' not in zero_text
    assert application.image_kernel_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-image-kernel.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.image_kernel_handler.calls == 3
    assert application.linear_handler.calls == 0
    assert application.runtime.acquire_count == 3  # type: ignore[attr-defined]


def _export(application: object, run_id: str, key: str) -> str:
    artifact = application.coordinator.export_run("session-a", run_id, key)  # type: ignore[attr-defined]
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(text))
    assert exported.provenance is not None
    return text


def _output(text: str, output_id: str) -> object:
    exported = ExportEnvelope.model_validate(json.loads(text))
    return next(item for item in exported.results.outputs if item.output_id == output_id)


def _finite(text: str) -> bool:
    def walk(value: object) -> bool:
        if isinstance(value, float):
            return math.isfinite(value)
        if isinstance(value, dict):
            return all(walk(item) for item in value.values())
        if isinstance(value, list):
            return all(walk(item) for item in value)
        return True

    return walk(json.loads(text))
