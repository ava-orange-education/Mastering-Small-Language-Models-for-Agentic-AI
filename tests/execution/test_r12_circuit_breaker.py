"""Packaged catalog, coordinator, replay, and export for circuit breakers."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch12.circuit_breaker_simulation"
_REQUESTS = [[0, "timeout"], [1, "timeout"], [2, "ok"], [3, "timeout"], [4, "ok"], [5, "ok"]]


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "failure_threshold": 2,
        "cooldown_ticks": 3,
        "requests": _REQUESTS,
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


def _trace(run: object) -> list[tuple[object, ...]]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}["trace"].table
    assert table is not None
    rows: list[tuple[object, ...]] = []
    for row in table.rows:
        rows.append(tuple(None if cell.state != "finite" else cell.value for cell in row))
    return rows


def test_r12_breaker_discovery_and_a_bad_script_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter12 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_12")
    assert chapter12.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", requests=[]))
    skipped = application.coordinator.submit(
        "session-a",
        _request("bad-outcome", requests=[[0, "timeout"], [1, "timeout"], [2, "error"]]),
    )
    assert rejected.state == "rejected" and skipped.state == "rejected"
    assert rejected.result is None and skipped.result is None
    assert application.breaker_handler.calls == 0
    assert application.breaker_handler.mock_calls == 0
    assert application.worker_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r12_breaker_replays_and_exports_the_finite_trace() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _trace(primary) == [
        (0, 0, 0, 0, 1, 2),
        (1, 0, 1, 0, 1, 2),
        (2, 1, 1, 1, 0, None),
        (3, 1, 1, 1, 0, None),
        (4, 2, 0, 2, 1, 1),
        (5, 0, 0, 0, 1, 1),
    ]
    assert _value(primary, "dispatch_count") == 4
    assert _value(primary, "fail_fast_count") == 2
    assert _value(primary, "probe_count") == 1
    assert _value(primary, "final_state") == 0
    assert application.breaker_handler.calls == 1
    assert application.breaker_handler.mock_calls == 4
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.breaker_handler.calls == 1
    assert application.breaker_handler.mock_calls == 4
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "circuit_breaker_simulation"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(290, 292), (290, 292)]
    assert provenance.source_refs[0].section_label == "C12-A08"
    assert provenance.source_refs[1].section_label == "Chapter 12 section 5"
    text = " ".join(provenance.limitations)
    assert "C12-A08" in text and "290-292" in text and "supplementary" in text
    assert "read-only" in text and "request digest" in text
    assert "Failure threshold is 2." in text
    assert "Cooldown is 3 ticks." in text
    assert "Request count is 6." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch12.circuit_breaker_simulation_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("closed-state dispatch")
    artifact = application.coordinator.export_run(
        "session-a",
        primary.run_id,
        "exports/session-a/circuit-breaker.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == primary.result.provenance
    assert exported.results.outputs == primary.result.outputs
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert _finite(exported_text)
    assert application.breaker_handler.calls == 1
    assert application.breaker_handler.mock_calls == 4
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-breaker.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.breaker_handler.calls == 1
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
