"""Packaged catalog, coordinator, replay, and export for route selection."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch18.constrained_route_selection"
_EVIDENCE = (
    "selected|1|generalist|8400|1|120,512,18000,70|"
    "generalist:8400:90,512,18000,70:1:1:;"
    "expert:9200:160,400,15000,60:1:1:latency_exceeded"
)


def _request(action_id: str, available: object = True) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "max_latency_ms": 120,
            "max_memory_mib": 512,
            "max_peak_power_mw": 18000,
            "max_thermal_load_units": 70,
            "require_local": True,
            "candidates": [
                {
                    "route_id": "generalist",
                    "quality_bps": 8400,
                    "latency_ms": 90,
                    "memory_mib": 512,
                    "peak_power_mw": 18000,
                    "thermal_load_units": 70,
                    "available": True,
                    "is_local": True,
                },
                {
                    "route_id": "expert",
                    "quality_bps": 9200,
                    "latency_ms": 160,
                    "memory_mib": 400,
                    "peak_power_mw": 15000,
                    "thermal_load_units": 60,
                    "available": available,
                    "is_local": True,
                },
            ],
        },
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r18_route_discovery_and_a_bad_row_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter18 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_18")
    assert chapter18.experiment_ids[1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("malformed", "false"))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.routing_handler.calls == 0
    assert application.joule_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r18_route_selection_replays_and_exports_the_generalist() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "status").value == 1
    assert _scalar(primary, "feasible_count").value == 1
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert outputs["selected_quality"].table.rows[0][0].value == 8400
    assert [cell.value for cell in outputs["assessments"].table.rows[0]] == [1, 0, 0, 0, 0, 0, 0]
    assert [cell.value for cell in outputs["assessments"].table.rows[1]] == [0, 0, 0, 1, 0, 0, 0]
    assert application.routing_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.routing_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "constrained_route_selection"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(421, 421), (423, 423), (437, 437)]
    assert [ref.section_label for ref in provenance.source_refs] == [
        "C18-M02",
        "C18-M04",
        "worked routing example",
    ]
    text = " ".join(provenance.limitations)
    assert "C18-M02" in text and "421" in text and "423" in text and "437" in text
    assert "supplementary" in text
    assert "Status is selected." in text
    assert "Selected route is generalist." in text
    assert "Quality is 8400." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch18.constrained_route_selection_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/route-selection.json")
    assert "generalist" in exported
    assert application.routing_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-route.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.routing_handler.calls == 1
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
