"""Packaged catalog, coordinator, replay, and export for staged ETL."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch16.staged_etl_simulation"
_STEPS = (
    {"step_id": "a", "delta_units": 3, "step_check_passed": True},
    {"step_id": "b", "delta_units": -2, "step_check_passed": True},
    {"step_id": "c", "delta_units": 5, "step_check_passed": True},
)


def _request(action_id: str, source: object, steps: object, final: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "source_values": source,
            "steps": steps,
            "final_check_passed": final,
        },
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r16_etl_discovery_and_a_bad_step_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter16 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_16")
    assert chapter16.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    unused = (
        {"step_id": "a", "delta_units": 3, "step_check_passed": False},
        {"step_id": "b", "delta_units": 101, "step_check_passed": True},
    )
    rejected = (
        application.coordinator.submit("session-a", _request("empty", [], (), True)),
        application.coordinator.submit("session-a", _request("unused", [2, -1, 0], unused, True)),
        application.coordinator.submit("session-a", _request("duplicate", [2], (_STEPS[0], _STEPS[0]), True)),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.etl_handler.calls == 0
    assert application.workflow_handler.calls == 0
    assert application.selection_handler.calls == 0
    assert application.stage_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r16_etl_replays_and_exports_the_commit() -> None:
    application = compose()
    source = [2, -1, 0]
    primary = application.coordinator.submit("session-a", _request("primary", source, _STEPS, True))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert source == [2, -1, 0]
    assert _scalar(primary, "status").value == 1
    assert _scalar(primary, "path").value == 1
    assert _scalar(primary, "final_check").value == 1
    assert _scalar(primary, "validated_count").value == 3
    outputs = {item.output_id: item for item in primary.result.outputs}
    values = outputs["committed_values"].table
    assert values is not None
    assert [row[0].value for row in values.rows] == [8, 5, 6]
    assert outputs["failure_reason"].table.rows[0][0].reason_code == "no_failure"
    assert outputs["failed_step"].table.rows[0][0].reason_code == "no_failure"
    assert application.etl_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", source, _STEPS, True))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.etl_handler.calls == 1
    stopped_steps = (
        _STEPS[0],
        {"step_id": "b", "delta_units": -2, "step_check_passed": False},
        _STEPS[2],
    )
    stopped = application.coordinator.submit("session-a", _request("stopped", source, stopped_steps, True))
    assert stopped.state == "succeeded"
    assert _scalar(stopped, "status").value == 2
    assert _scalar(stopped, "final_check").value == 3
    assert _scalar(stopped, "validated_count").value == 1
    stopped_outputs = {item.output_id: item for item in stopped.result.outputs}
    assert stopped_outputs["committed_values"].table.rows[0][0].state == "unavailable"
    assert stopped_outputs["failed_step"].table.rows[0][0].reason_code == "b"
    assert stopped_outputs["failure_reason"].table.rows[0][0].reason_code == "step_validation_failed"
    assert application.etl_handler.calls == 2
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "staged_etl_simulation"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(385, 386), (385, 386)]
    assert [ref.section_label for ref in provenance.source_refs] == ["C16-A09", "C16-A10"]
    assert provenance.source_refs[0].code_ids == ("Code 16.4.py",)
    text = " ".join(provenance.limitations)
    assert "C16-A09" in text and "C16-A10" in text and "Code 16.4.py" in text
    assert "supplementary" in text
    assert "Status is committed." in text
    assert "Committed values are 8,5,6." in text
    assert "Path is transformed." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch16.staged_etl_simulation_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference is not None
    assert passed[0].evidence_reference.startswith("committed|transformed|passed|||a,b,c|")
    exported = _export(application, primary.run_id, "exports/session-a/staged-etl.json")
    assert "committed|transformed|passed|||a,b,c|" in exported
    assert "8,5,6" in exported
    assert application.etl_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-etl.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.etl_handler.calls == 2
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]


def _export(application: object, run_id: str, key: str) -> str:
    artifact = application.coordinator.export_run("session-a", run_id, key)  # type: ignore[attr-defined]
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(text))
    assert exported.provenance is not None
    assert _finite(text)
    return text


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
