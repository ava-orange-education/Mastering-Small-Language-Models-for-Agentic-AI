"""Packaged catalog, coordinator, replay, and export for policy selection."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch16.constrained_policy_selection"
_ROWS = (
    {"policy_id": "a", "utility_units": 8, "cost_units": 10, "latency_ms": 100, "risk_units": 4, "passes_required_gate": True},
    {"policy_id": "b", "utility_units": 9, "cost_units": 9, "latency_ms": 90, "risk_units": 3, "passes_required_gate": True},
    {"policy_id": "c", "utility_units": 12, "cost_units": 11, "latency_ms": 80, "risk_units": 2, "passes_required_gate": True},
    {"policy_id": "d", "utility_units": 15, "cost_units": 5, "latency_ms": 50, "risk_units": 1, "passes_required_gate": False},
    {"policy_id": "e", "utility_units": 9, "cost_units": 10, "latency_ms": 100, "risk_units": 4, "passes_required_gate": True},
)


def _request(action_id: str, rows: object, **budgets: object) -> RunRequest:
    values: dict[str, object] = {
        "max_cost_units": 10,
        "max_latency_ms": 100,
        "max_risk_units": 4,
        "candidates": rows,
    }
    values.update(budgets)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r16_policy_discovery_and_a_bad_row_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter16 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_16")
    assert chapter16.experiment_ids[1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    unused = (
        _ROWS[1],
        {"policy_id": "z", "utility_units": 10001, "cost_units": 0, "latency_ms": 0, "risk_units": 0, "passes_required_gate": True},
    )
    rejected = (
        application.coordinator.submit("session-a", _request("empty", ())),
        application.coordinator.submit("session-a", _request("duplicate", (_ROWS[0], _ROWS[0]))),
        application.coordinator.submit("session-a", _request("unused", unused)),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.selection_handler.calls == 0
    assert application.stage_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r16_policy_replays_and_exports_the_selection() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", _ROWS))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "status").value == 1
    assert _scalar(primary, "feasible_count").value == 3
    table = {item.output_id: item for item in primary.result.outputs}["assessments"].table
    utility = {item.output_id: item for item in primary.result.outputs}["selected_utility"].table
    assert table is not None and utility is not None
    assert [row[0].value for row in table.rows] == [1, 1, 0, 0, 1]
    assert [row[1].value for row in table.rows] == [0, 0, 0, 1, 0]
    assert [row[2].value for row in table.rows] == [0, 0, 1, 0, 0]
    assert utility.rows[0][0].state == "finite"
    assert utility.rows[0][0].value == 9
    assert application.selection_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", _ROWS))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.selection_handler.calls == 1
    none = application.coordinator.submit(
        "session-a",
        _request(
            "none",
            ({"policy_id": "d", "utility_units": 15, "cost_units": 0, "latency_ms": 0, "risk_units": 0, "passes_required_gate": False},),
        ),
    )
    assert none.state == "succeeded"
    assert _scalar(none, "status").value == 2
    assert _scalar(none, "feasible_count").value == 0
    absent = {item.output_id: item for item in none.result.outputs}["selected_utility"].table
    assert absent is not None
    assert absent.rows[0][0].state == "unavailable"
    assert absent.rows[0][0].reason_code == "no_feasible_policy"
    assert application.selection_handler.calls == 2
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "constrained_policy_selection"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(374, 374)]
    assert provenance.source_refs[0].section_label == "C16-M02"
    text = " ".join(provenance.limitations)
    assert "C16-M02" in text and "374" in text and "supplementary" in text
    assert "Selected policy is b with utility 9." in text
    assert "Feasible count is 3." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch16.constrained_policy_selection_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference is not None
    assert passed[0].evidence_reference.startswith("selected|3|b|9|")
    exported = _export(application, primary.run_id, "exports/session-a/policy-selection.json")
    assert "selected|3|b|9|" in exported
    assert application.selection_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-policy.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.selection_handler.calls == 2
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
