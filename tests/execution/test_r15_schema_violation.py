"""Packaged catalog, coordinator, replay, and export for schema-violation rate."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch15.schema_violation_rate"


def _request(action_id: str, total: object, invalid: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"total_responses": total, "invalid_responses": invalid},
    )


def _rate_cell(run: object) -> object:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}["violation_rate"].table
    assert table is not None
    return table.rows[0][0]


def test_r15_violation_discovery_and_a_bad_window_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter15 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_15")
    assert chapter15.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = (
        application.coordinator.submit("session-a", _request("empty-invalid", 0, 1)),
        application.coordinator.submit("session-a", _request("above", 100, 101)),
        application.coordinator.submit("session-a", _request("over", 10_001, 0)),
        application.coordinator.submit("session-a", _request("bool", True, 0)),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.violation_handler.calls == 0
    assert application.risk_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r15_violation_replays_zero_and_unavailable_rates() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("sample", 100, 11))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _rate_cell(primary).state == "finite"
    assert _rate_cell(primary).value == 0.11
    assert application.violation_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("sample", 100, 11))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.violation_handler.calls == 1
    zero = application.coordinator.submit("session-a", _request("zero", 100, 0))
    empty = application.coordinator.submit("session-a", _request("empty", 0, 0))
    assert zero.state == "succeeded" and empty.state == "succeeded"
    assert _rate_cell(zero).state == "finite"
    assert _rate_cell(zero).value == 0.0
    assert type(_rate_cell(zero).value) is float
    assert _rate_cell(empty).state == "unavailable"
    assert _rate_cell(empty).reason_code == "zero_total_responses"
    assert _rate_cell(empty).value is None
    assert application.violation_handler.calls == 3
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "schema_violation_rate"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(357, 357), (366, 366)]
    assert provenance.source_refs[0].section_label == "C15-M02"
    assert provenance.source_refs[1].section_label == "solved exercise"
    text = " ".join(provenance.limitations)
    assert "C15-M02" in text and "357" in text and "366" in text
    assert "both counts" in text and "supplementary" in text
    assert "Rate is 0.11." in text
    empty_text = " ".join(empty.result.provenance.limitations)
    assert "Rate is unavailable: zero_total_responses." in empty_text
    assert "Rate is 0.0." not in empty_text
    zero_text = " ".join(zero.result.provenance.limitations)
    assert "Rate is 0.0." in zero_text
    assert "zero_total_responses" not in zero_text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch15.schema_violation_rate_required_outputs"
    ]
    empty_check = [
        check
        for check in empty.result.checks
        if check.check_id == "ch15.schema_violation_rate_required_outputs"
    ]
    assert passed[0].status == "pass" and passed[0].evidence_reference == "100|11|0.11"
    assert empty_check[0].status == "pass"
    assert empty_check[0].evidence_reference == "0|0|zero_total_responses"
    sample_export = _export(application, primary.run_id, "exports/session-a/violation-sample.json")
    zero_export = _export(application, zero.run_id, "exports/session-a/violation-zero.json")
    empty_export = _export(application, empty.run_id, "exports/session-a/violation-empty.json")
    assert "100|11|0.11" in sample_export
    assert "100|0|0.0" in zero_export and "zero_total_responses" not in zero_export
    assert "0|0|zero_total_responses" in empty_export
    assert '"state":"unavailable"' in empty_export
    assert '"reason_code":"zero_total_responses"' in empty_export
    assert application.violation_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-violation.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.violation_handler.calls == 3
    assert application.runtime.acquire_count == 3  # type: ignore[attr-defined]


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
