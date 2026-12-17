"""Packaged catalog, coordinator, replay, and export for the learning-rate schedule."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch04.learning_rate_schedule"
_STEPS = [0, 1, 2, 3, 4, 5, 6]


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "total_steps": 6,
        "warmup_steps": 2,
        "eta_min": 0.2,
        "eta_max": 0.8,
        "steps": _STEPS,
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


def test_r05_schedule_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert discovered[-1].experiment_version == "0.1.0"
    chapter4 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_04")
    assert _EXPERIMENT in chapter4.experiment_ids
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", steps=[]))
    over_limit = application.coordinator.submit("session-a", _request("long", total_steps=65, steps=[0]))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.schedule_handler.calls == 0
    assert application.arithmetic_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_schedule_submit_replays_and_exports_requested_rates() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("steps"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    schedule = outputs["schedule"].table
    assert schedule is not None and len(schedule.rows) == 7
    steps = [row[0].value for row in schedule.rows]
    rates = [row[1].value for row in schedule.rows]
    assert steps == _STEPS
    expected = [
        0.0,
        0.4,
        0.8,
        0.5 + 0.15 * math.sqrt(2),
        0.5,
        0.5 - 0.15 * math.sqrt(2),
        0.2,
    ]
    for actual, target in zip(rates, expected, strict=True):
        assert isinstance(actual, float)
        assert math.isfinite(actual) and actual >= 0.0
        assert actual <= 0.8
        assert math.isclose(actual, target, rel_tol=1e-12, abs_tol=1e-12)
    assert rates[0] == 0.0 and rates[2] == 0.8 and rates[6] == 0.2
    assert outputs["total_steps"].scalar is not None and outputs["total_steps"].scalar.value == 6
    assert outputs["warmup_steps"].scalar is not None and outputs["warmup_steps"].scalar.value == 2
    assert outputs["query_count"].scalar is not None and outputs["query_count"].scalar.value == 7
    assert application.schedule_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("steps"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.schedule_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_learning_rate_schedule"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].printed_pages.start == 103
    assert provenance.source_refs[0].printed_pages.end == 103
    text = " ".join(provenance.limitations)
    assert "C04-M05" in text
    assert "warmup_cosine" in text
    assert "zero-based" in text
    assert "binary64" in text
    assert "request digest" in text
    assert "W=0 starts at eta_max" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch04.learning_rate_schedule_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    repeated = application.coordinator.submit("session-a", _request("order", steps=[6, 2, 0, 2]))
    assert repeated.state == "succeeded" and repeated.result is not None
    repeated_table = {item.output_id: item for item in repeated.result.outputs}["schedule"].table
    assert repeated_table is not None
    assert [row[0].value for row in repeated_table.rows] == [6, 2, 0, 2]
    assert [row[1].value for row in repeated_table.rows] == [0.2, 0.8, 0.0, 0.8]
    artifact = application.coordinator.export_run(
        "session-a",
        repeated.run_id,
        "exports/session-a/learning-rate-schedule.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.normalized_parameters["steps"] == [6, 2, 0, 2]
    assert exported.provenance == repeated.result.provenance
    assert "NaN" not in body and "Infinity" not in body
    assert "0.2" in body and "0.8" in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            repeated.run_id,
            "exports/stolen-learning-rate.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.schedule_handler.calls == 2
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
