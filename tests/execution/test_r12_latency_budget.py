"""Packaged catalog, coordinator, replay, and export for latency budgets."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch12.latency_budget_critical_path"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "stage_ids": ["s1", "s2", "s3", "s4"],
        "durations": [15, 20, 100, 10],
        "edges": [["s1", "s2"], ["s2", "s3"], ["s3", "s4"]],
        "queue_ms": 25,
        "retry_ms": 30,
    }
    parameters.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=parameters,
    )


def _table(run: object, output_id: str) -> list[list[object]]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    assert table is not None
    return [list(row) for row in table.rows]


def _ms(run: object, output_id: str) -> int:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and type(scalar.value) is int
    return scalar.value


def test_r12_discovery_and_a_cycle_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter12 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_12")
    assert chapter12.experiment_ids[0] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request(
            "cycle",
            stage_ids=["ready", "a", "b"],
            durations=[5, 1, 1],
            edges=[["a", "b"], ["b", "a"]],
            queue_ms=0,
            retry_ms=0,
        ),
    )
    malformed = application.coordinator.submit(
        "session-a",
        _request("malformed", durations=[True, 1, 1, 1]),
    )
    assert rejected.state == "rejected" and malformed.state == "rejected"
    assert rejected.result is None and malformed.result is None
    assert application.budget_handler.calls == 0
    assert application.latency_handler.calls == 0
    assert application.scoped_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r12_budget_replays_and_exports_exact_integers() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    finishes = _table(primary, "finishes")
    path = _table(primary, "critical_path")
    assert [row[1].reason_code for row in finishes] == ["s1", "s2", "s3", "s4"]
    assert [row[2].value for row in finishes] == [15, 35, 135, 145]
    assert [row[1].reason_code for row in path] == ["s1", "s2", "s3", "s4"]
    assert _ms(primary, "stage_sum") == 145
    assert _ms(primary, "critical_path_duration") == 145
    assert _ms(primary, "queue_ms") == 25
    assert _ms(primary, "retry_ms") == 30
    assert _ms(primary, "serial_total") == 200
    assert _ms(primary, "dag_total") == 200
    assert application.budget_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.budget_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "latency_budget_critical_path"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(281, 281)]
    assert provenance.source_refs[0].section_label == "C12-M01"
    text = " ".join(provenance.limitations)
    assert "C12-M01" in text and "281" in text and "supplementary" in text
    assert "milliseconds" in text and "unlimited" in text and "request digest" in text
    assert "Stage count is 4." in text and "Edge count is 3." in text
    assert "Queue delay is 25 ms." in text and "Retry delay is 30 ms." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch12.latency_budget_critical_path_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("declaration-order finish times")
    artifact = application.coordinator.export_run(
        "session-a",
        primary.run_id,
        "exports/session-a/latency-budget.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == primary.result.provenance
    assert exported.results.outputs == primary.result.outputs
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert _finite(exported_text)
    assert application.budget_handler.calls == 1
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-budget.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.budget_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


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
