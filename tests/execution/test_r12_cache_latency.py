"""Packaged catalog, coordinator, replay, and export for cache latency."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch12.cache_latency_budget"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "hit_ms": 12,
        "miss_ms": 180,
        "hit_bps": 6000,
        "target_ms": 80,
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


def _value(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar.value


def _interval(run: object) -> list[int]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}["feasible_interval"].table
    assert table is not None
    return [row[0].value for row in table.rows] if not table.rows else [
        table.rows[0][0].value,
        table.rows[0][1].value,
    ]


def _export(application: object, run_id: str, name: str) -> str:
    artifact = application.coordinator.export_run(  # type: ignore[attr-defined]
        "session-a",
        run_id,
        f"exports/session-a/{name}.json",
    )
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    return body.decode("utf-8")


def test_r12_cache_discovery_and_a_bad_rate_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter12 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_12")
    assert chapter12.experiment_ids[1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("rate", hit_bps=10_001))
    negative = application.coordinator.submit("session-a", _request("negative", target_ms=-1))
    assert rejected.state == "rejected" and negative.state == "rejected"
    assert rejected.result is None and negative.result is None
    assert application.cache_handler.calls == 0
    assert application.budget_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r12_cache_replays_and_exports_feasible_and_infeasible() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _value(primary, "numerator") == 792_000
    assert _value(primary, "denominator") == 10_000
    assert _value(primary, "estimated_mean_ms") == pytest.approx(79.2, rel=1e-12, abs=1e-12)
    assert _value(primary, "target_met") == 1
    assert _value(primary, "feasible") == 1
    assert _interval(primary) == [5953, 10_000]
    assert application.cache_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.cache_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "cache_latency_budget"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(291, 291), (299, 299)]
    assert provenance.source_refs[0].section_label == "C12-M02"
    assert provenance.source_refs[1].section_label == "Solved exercise"
    text = " ".join(provenance.limitations)
    assert "C12-M02" in text and "291" in text and "299" in text
    assert "supplementary" in text and "milliseconds" in text and "basis" in text
    assert "analytical mean latency estimate" in text and "request digest" in text
    assert "Hit path is 12 ms." in text and "Miss path is 180 ms." in text
    assert "Hit rate is 6000 basis points." in text and "Target is 80 ms." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch12.cache_latency_budget_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("exact numerator accounting")
    feasible_text = _export(application, primary.run_id, "feasible")
    feasible = ExportEnvelope.model_validate(json.loads(feasible_text))
    assert feasible.provenance == primary.result.provenance
    assert feasible.results.outputs == primary.result.outputs
    assert _finite(feasible_text)
    blocked = application.coordinator.submit("session-a", _request("blocked", target_ms=5))
    assert blocked.state == "succeeded" and blocked.result is not None
    assert _value(blocked, "feasible") == 0
    assert _value(blocked, "target_met") == 0
    assert _interval(blocked) == []
    blocked_text = _export(application, blocked.run_id, "infeasible")
    blocked_export = ExportEnvelope.model_validate(json.loads(blocked_text))
    assert blocked_export.provenance == blocked.result.provenance
    assert blocked_export.results.outputs == blocked.result.outputs
    assert '"lower_bps": 5953' not in blocked_text
    assert _finite(blocked_text)
    assert application.cache_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-cache.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.cache_handler.calls == 2
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]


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
