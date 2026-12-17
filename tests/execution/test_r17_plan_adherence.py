"""Packaged catalog, coordinator, replay, and export for plan adherence."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch17.plan_adherence"


def _step(step_id: str, checkpoint: str | None, compatible: bool, compliant: bool) -> dict[str, object]:
    return {
        "step_id": step_id,
        "checkpoint_id": checkpoint,
        "compatible": compatible,
        "compliant": compliant,
    }


def _request(action_id: str, required: object, steps: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"required_checkpoint_ids": required, "steps": steps},
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r17_adherence_discovery_and_a_bad_step_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter17 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_17")
    assert chapter17.experiment_ids[0] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = (
        application.coordinator.submit(
            "session-a",
            _request("unknown", ["A"], (_step("s1", "A", True, True), _step("s2", "Z", True, False))),
        ),
        application.coordinator.submit("session-a", _request("duplicate", ["A", "A"], ())),
        application.coordinator.submit("session-a", _request("wide", [f"c{index}" for index in range(9)], ())),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.adherence_handler.calls == 0
    assert application.composite_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r17_adherence_replays_and_exports_the_empty_trajectory() -> None:
    application = compose()
    steps = (
        _step("s1", "A", True, True),
        _step("s2", "B", True, True),
        _step("s3", "C", False, True),
        _step("s4", None, True, True),
    )
    primary = application.coordinator.submit("session-a", _request("primary", ["A", "B", "C"], steps))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "numerator").value == 3
    assert _scalar(primary, "denominator").value == 4
    assert _scalar(primary, "violation_count").value == 0
    assert _scalar(primary, "coverage_complete").value == 0
    assert _scalar(primary, "covered_count").value == 2
    assert _scalar(primary, "missing_count").value == 1
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert outputs["adherence"].table.rows[0][0].value == 0.75
    assert [row[0].value for row in outputs["terms"].table.rows] == [1, 1, 0, 1]
    assert application.adherence_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", ["A", "B", "C"], steps))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.adherence_handler.calls == 1
    blank = application.coordinator.submit("session-a", _request("blank", ["A", "B", "C"], ()))
    assert blank.state == "succeeded"
    assert _scalar(blank, "numerator").value == 0
    assert _scalar(blank, "denominator").value == 0
    absent = {item.output_id: item for item in blank.result.outputs}["adherence"].table
    assert absent.rows[0][0].state == "unavailable"
    assert absent.rows[0][0].reason_code == "zero_executed_steps"
    assert application.adherence_handler.calls == 2
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "plan_adherence"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(402, 402)]
    assert provenance.source_refs[0].section_label == "C17-M01"
    text = " ".join(provenance.limitations)
    assert "C17-M01" in text and "402" in text and "supplementary" in text
    assert "Score is 0.75." in text
    assert "Violations are 0." in text
    assert "Missing checkpoints are C." in text
    assert "task-success" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch17.plan_adherence_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == "3/4|0.75|0|0|A,B|C|1,1,0,1"
    exported = _export(application, blank.run_id, "exports/session-a/plan-adherence.json")
    assert '"state":"unavailable"' in exported
    assert "zero_executed_steps" in exported
    assert application.adherence_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            blank.run_id,
            "exports/stolen-adherence.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.adherence_handler.calls == 2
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
