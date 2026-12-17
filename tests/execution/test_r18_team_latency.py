"""Packaged catalog, coordinator, replay, and export for team latency."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch18.team_latency_proxy"
_EVIDENCE = "3|3|120|a|45|165|a:120;b:70;c:90|a,b:20;b,c:15;a,c:10"


def _request(action_id: str, receiver: str = "b") -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "agents": [
                {"agent_id": "a", "processing_ms": 120},
                {"agent_id": "b", "processing_ms": 70},
                {"agent_id": "c", "processing_ms": 90},
            ],
            "communications": [
                {"sender_id": "a", "receiver_id": receiver, "communication_ms": 20},
                {"sender_id": "b", "receiver_id": "c", "communication_ms": 15},
                {"sender_id": "a", "receiver_id": "c", "communication_ms": 10},
            ],
        },
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r18_latency_discovery_and_a_bad_edge_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter18 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_18")
    assert chapter18.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("self", "a"))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.proxy_handler.calls == 0
    assert application.validation_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r18_team_latency_replays_and_exports_the_proxy() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "agent_count").value == 3
    assert _scalar(primary, "communication_count").value == 3
    assert _scalar(primary, "max_processing_ms").value == 120
    assert _scalar(primary, "communication_sum_ms").value == 45
    assert _scalar(primary, "team_latency_ms").value == 165
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert [row[0].value for row in outputs["agents"].table.rows] == [120, 70, 90]
    assert [row[1].value for row in outputs["agents"].table.rows] == [1, 0, 0]
    assert [row[0].value for row in outputs["communications"].table.rows] == [20, 15, 10]
    assert application.proxy_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.proxy_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "team_latency_proxy"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(428, 428), (437, 437)]
    assert [ref.section_label for ref in provenance.source_refs] == ["C18-M06", "solved exercise"]
    text = " ".join(provenance.limitations)
    assert "C18-M06" in text and "428" in text and "437" in text and "supplementary" in text
    assert "fully overlaps" in text
    assert "serialized and counted once" in text
    assert "Maximum processing is 120 ms." in text
    assert "Communication sum is 45 ms." in text
    assert "Team latency is 165 ms." in text
    assert "Tied agents are a." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch18.team_latency_proxy_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/team-latency.json")
    assert "165" in exported
    assert application.proxy_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-latency.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.proxy_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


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
