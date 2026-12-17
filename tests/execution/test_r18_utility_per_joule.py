"""Packaged catalog, coordinator, replay, and export for utility per joule."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch18.utility_per_joule"
_ROWS = [
    {"dimension_id": "d1", "score_bps": 8200, "weight_bps": 4000},
    {"dimension_id": "d2", "score_bps": 9100, "weight_bps": 3500},
    {"dimension_id": "d3", "score_bps": 7600, "weight_bps": 2500},
]
_EVIDENCE = (
    "3|83650000|100000000|0.8365|45000000|45.0|"
    "0.018588888888888887|83650000|4500000000|"
    "d1:32800000;d2:31850000;d3:19000000"
)


def _request(action_id: str, power: int, duration: int) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "dimensions": _ROWS,
            "average_power_mw": power,
            "duration_ms": duration,
        },
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r18_utility_discovery_and_a_bad_weight_sum_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter18 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_18")
    assert chapter18.experiment_ids[0] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    request = _request("low-weight", 18000, 2500)
    request.parameter_overrides["dimensions"] = [
        {"dimension_id": "d1", "score_bps": 8200, "weight_bps": 4000},
        {"dimension_id": "d2", "score_bps": 9100, "weight_bps": 3499},
        {"dimension_id": "d3", "score_bps": 7600, "weight_bps": 2500},
    ]
    rejected = application.coordinator.submit("session-a", request)
    assert rejected.state == "rejected" and rejected.result is None
    assert application.joule_handler.calls == 0
    assert application.penalized_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r18_utility_replays_and_exports_unavailable_efficiency() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", 18000, 2500))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "dimension_count").value == 3
    assert _scalar(primary, "utility_numerator").value == 83650000
    assert _scalar(primary, "utility_denominator").value == 100000000
    assert _scalar(primary, "utility").value == 0.8365
    assert _scalar(primary, "energy_uj").value == 45000000
    assert _scalar(primary, "energy_j").value == 45.0
    assert _scalar(primary, "efficiency_numerator").value == 83650000
    assert _scalar(primary, "efficiency_denominator").value == 4500000000
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert outputs["utility_per_joule"].table.rows[0][0].value == 1673 / 90000
    assert [row[0].value for row in outputs["products"].table.rows] == [
        32800000,
        31850000,
        19000000,
    ]
    assert application.joule_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", 18000, 2500))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.joule_handler.calls == 1
    idle = application.coordinator.submit("session-a", _request("idle", 0, 2500))
    assert idle.state == "succeeded"
    assert _scalar(idle, "utility").value == 0.8365
    assert _scalar(idle, "energy_uj").value == 0
    assert _scalar(idle, "energy_j").value == 0.0
    assert _scalar(idle, "efficiency_numerator").value == 0
    assert _scalar(idle, "efficiency_denominator").value == 0
    cell = {item.output_id: item for item in idle.result.outputs}["utility_per_joule"].table
    assert cell.rows[0][0].state == "unavailable"
    assert cell.rows[0][0].reason_code == "zero_task_energy"
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "utility_per_joule"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(419, 422), (436, 437)]
    assert [ref.section_label for ref in provenance.source_refs] == ["C18-M01", "solved exercise"]
    text = " ".join(provenance.limitations)
    assert "C18-M01" in text and "419" in text and "436" in text and "supplementary" in text
    assert "Utility is 0.8365." in text
    assert "Energy is 45.0 J." in text
    assert "Utility per joule is 0.018588888888888887 1/J." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch18.utility_per_joule_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, idle.run_id, "exports/session-a/utility-per-joule.json")
    assert '"state":"unavailable"' in exported
    assert "zero_task_energy" in exported
    assert application.joule_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            idle.run_id,
            "exports/stolen-utility.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.joule_handler.calls == 2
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
