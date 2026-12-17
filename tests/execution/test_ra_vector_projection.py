"""Packaged catalog, coordinator, replay, and export for vector projection."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appb.vector_projection_and_residual"
_COMPONENT = 10 / math.sqrt(5)
_EVIDENCE = f"10|5|2/1|{_COMPONENT}|4/1,2/1|-1/1,2/1"


def _request(action_id: str, x: list[int], direction: list[int]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"x": x, "direction": direction},
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    return {item.output_id: item for item in result.outputs}[output_id].scalar


def test_ra_projection_discovery_and_a_zero_direction_acquires_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_B")
    assert appendix.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", [1, 0], [0, 0]))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.projection_handler.calls == 0
    assert application.image_kernel_handler.calls == 0
    assert application.matrix_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_projection_replay_exports_exact_rationals() -> None:
    application = compose()
    x = [3, 4]
    direction = [2, 1]
    primary = application.coordinator.submit("session-a", _request("primary", x, direction))
    assert x == [3, 4] and direction == [2, 1]
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "dot_product").value == 10
    assert _scalar(primary, "squared_norm").value == 5
    component = _scalar(primary, "signed_component")
    assert component.state == "finite" and type(component.value) is float
    assert math.isclose(component.value, _COMPONENT, rel_tol=1e-12, abs_tol=1e-12)
    outputs = {item.output_id: item for item in primary.result.outputs}
    coefficient = outputs["coefficient"].table.rows[0]
    assert (coefficient[0].value, coefficient[1].value) == (2, 1)
    projection = [(row[1].value, row[2].value) for row in outputs["projection"].table.rows]
    residual = [(row[1].value, row[2].value) for row in outputs["residual"].table.rows]
    assert projection == [(4, 1), (2, 1)]
    assert residual == [(-1, 1), (2, 1)]
    assert application.projection_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", x, direction))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.projection_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "vector_projection_and_residual"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(479, 482), (479, 482)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AB-M07", "AB-M08"]
    text = " ".join(provenance.limitations)
    assert "AB-M07" in text and "AB-M08" in text and "479" in text and "482" in text
    assert "rational" in text and "residual" in text and "1e-12" in text
    assert "Dot product is 10. Squared norm is 5." in text
    assert "Projection is 4/1,2/1." in text and "Residual is -1/1,2/1." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appb.vector_projection_and_residual_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/projection.json")
    assert _finite(exported)
    assert '"state":"unavailable"' not in exported
    half = application.coordinator.submit("session-a", _request("half", [1, 0], [1, 1]))
    half_text = _export(application, half.run_id, "exports/session-a/half-projection.json")
    assert "1/2" in half_text
    pairs = [
        (row[1].value, row[2].value)
        for row in _output(half_text, "projection").table.rows
    ]
    assert pairs == [(1, 2), (1, 2)]
    assert "-0.5" not in half_text
    zero = application.coordinator.submit("session-a", _request("zero", [1, -2], [2, 1]))
    zero_component = _output(
        _export(application, zero.run_id, "exports/session-a/orthogonal-projection.json"),
        "signed_component",
    ).scalar
    assert zero_component.state == "finite" and zero_component.value == 0.0
    assert application.projection_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-projection.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.projection_handler.calls == 3
    assert application.image_kernel_handler.calls == 0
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
