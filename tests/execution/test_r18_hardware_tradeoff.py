"""Packaged catalog, coordinator, replay, and export for hardware tradeoff."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch18.hardware_cost_tradeoff"
_EVIDENCE = (
    "selected|B|582000|58.2|A,B|"
    "652000;582000;662000|65.2;58.2;66.2|"
    "500000,80000,60000,12000;400000,104000,68000,10000;450000,120000,80000,12000"
)


def _request(action_id: str, latency: object = 100) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "weights_bps": {
                "latency": 5000,
                "energy": 2000,
                "memory": 2000,
                "reliability_penalty": 1000,
            },
            "designs": [
                {
                    "design_id": "A",
                    "latency": latency,
                    "energy": 40,
                    "memory": 30,
                    "reliability_penalty": 12,
                    "admissible": True,
                },
                {
                    "design_id": "B",
                    "latency": 80,
                    "energy": 52,
                    "memory": 34,
                    "reliability_penalty": 10,
                    "admissible": True,
                },
                {
                    "design_id": "C",
                    "latency": 90,
                    "energy": 60,
                    "memory": 40,
                    "reliability_penalty": 12,
                    "admissible": True,
                },
            ],
        },
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r18_hardware_discovery_and_a_bad_row_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    chapter18 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_18")
    assert chapter18.experiment_ids[4] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", 101))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.hardware_handler.calls == 0
    assert application.proxy_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r18_hardware_tradeoff_replays_and_exports_the_selection() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "status").value == 1
    assert _scalar(primary, "design_count").value == 3
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert [row[0].value for row in outputs["numerators"].table.rows] == [652000, 582000, 662000]
    assert [row[0].value for row in outputs["objectives"].table.rows] == [65.2, 58.2, 66.2]
    assert [row[0].value for row in outputs["frontier"].table.rows] == [1, 1, 0]
    assert outputs["selected_objective"].table.rows[0][0].value == 58.2
    assert application.hardware_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.hardware_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "hardware_cost_tradeoff"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(431, 431), (437, 437)]
    assert [ref.section_label for ref in provenance.source_refs] == ["C18-M07", "solved exercise"]
    text = " ".join(provenance.limitations)
    assert "C18-M07" in text and "431" in text and "437" in text and "supplementary" in text
    assert "Pareto" in text
    assert "Status is selected." in text
    assert "Frontier is A,B." in text
    assert "Selection is B at 58.2." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch18.hardware_cost_tradeoff_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/hardware-tradeoff.json")
    assert "58.2" in exported
    assert application.hardware_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-hardware.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.hardware_handler.calls == 1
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
