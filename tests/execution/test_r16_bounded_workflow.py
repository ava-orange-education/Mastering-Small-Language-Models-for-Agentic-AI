"""Packaged catalog, coordinator, replay, and export for workflow simulation."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch16.bounded_workflow_simulation"


def _stages(durations: tuple[int, ...], flags: tuple[bool, ...] | None = None) -> tuple[dict[str, object], ...]:
    chosen = (True, True, True, True) if flags is None else flags
    return tuple(
        {"duration_ticks": duration, "success": flag}
        for duration, flag in zip(durations, chosen, strict=False)
    )


def _request(action_id: str, deadline: int, budget: int, cost: int, stages: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "deadline_ticks": deadline,
            "execution_budget": budget,
            "execution_cost": cost,
            "stages": stages,
        },
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r16_workflow_discovery_and_a_bad_fixture_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter16 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_16")
    assert chapter16.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    skipped = _stages((1, 10001, 0, 0))
    rejected = (
        application.coordinator.submit("session-a", _request("short", 10, 5, 5, _stages((2, 3, 4)))),
        application.coordinator.submit("session-a", _request("skipped", 0, 5, 5, skipped)),
        application.coordinator.submit("session-a", _request("extra", 10, 5, 5, ({"duration_ticks": 1, "success": True, "note": 1},) * 4)),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.workflow_handler.calls == 0
    assert application.selection_handler.calls == 0
    assert application.stage_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r16_workflow_replays_and_exports_the_trace() -> None:
    application = compose()
    stages = _stages((2, 3, 4, 1))
    primary = application.coordinator.submit("session-a", _request("primary", 10, 5, 5, stages))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "status").value == 1
    assert _scalar(primary, "elapsed_ticks").value == 10
    assert _scalar(primary, "spent_budget").value == 5
    assert _scalar(primary, "remaining_budget").value == 0
    outputs = {item.output_id: item for item in primary.result.outputs}
    trace = outputs["trace"].table
    assert trace is not None
    assert [(row[0].value, row[1].value, row[2].value) for row in trace.rows] == [
        (0, 2, 1),
        (2, 5, 1),
        (5, 9, 1),
        (9, 10, 1),
    ]
    assert outputs["failure_stage"].table.rows[0][0].reason_code == "no_failure"
    assert outputs["failure_reason"].table.rows[0][0].reason_code == "no_failure"
    assert application.workflow_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", 10, 5, 5, stages))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.workflow_handler.calls == 1
    blocked = application.coordinator.submit("session-a", _request("blocked", 8, 5, 5, stages))
    assert blocked.state == "succeeded"
    assert _scalar(blocked, "elapsed_ticks").value == 5
    assert _scalar(blocked, "spent_budget").value == 0
    assert _scalar(blocked, "status").value == 2
    blocked_trace = {item.output_id: item for item in blocked.result.outputs}["trace"].table
    assert blocked_trace is not None and len(blocked_trace.rows) == 2
    assert {item.output_id: item for item in blocked.result.outputs}["failure_stage"].table.rows[0][0].reason_code == "execution"
    assert {item.output_id: item for item in blocked.result.outputs}["failure_reason"].table.rows[0][0].reason_code == "deadline_exceeded"
    assert application.workflow_handler.calls == 2
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "bounded_workflow_simulation"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(376, 377)]
    assert provenance.source_refs[0].section_label == "C16-A03"
    assert provenance.source_refs[0].code_ids == ("Code 16.1.py",)
    text = " ".join(provenance.limitations)
    assert "C16-A03" in text and "Code 16.1.py" in text and "supplementary" in text
    assert "Status is completed." in text
    assert "Failure fields are absent." in text
    assert "Spent budget is 5." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch16.bounded_workflow_simulation_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference is not None
    assert passed[0].evidence_reference.startswith("completed|10|5|0|||")
    exported = _export(application, primary.run_id, "exports/session-a/bounded-workflow.json")
    assert "completed|10|5|0|||" in exported
    assert application.workflow_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-workflow.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.workflow_handler.calls == 2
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
