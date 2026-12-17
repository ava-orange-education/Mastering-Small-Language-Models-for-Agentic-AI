"""Packaged catalog, coordinator, replay, and export for continuous batching."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch14.continuous_batching_simulation"
_REFERENCE = (
    {"request_id": "A", "arrival_tick": 0, "output_tokens": 3},
    {"request_id": "B", "arrival_tick": 0, "output_tokens": 1},
    {"request_id": "C", "arrival_tick": 1, "output_tokens": 2},
    {"request_id": "D", "arrival_tick": 1, "output_tokens": 1},
)
_FULL = (
    "7|2|0:A,B/A,B/B;1:C/A,C/;2:/A,C/A,C;3:D/D/D|"
    "A:completed:0:0:2;B:completed:0:0:0;C:completed:1:1:2;D:completed:3:3:3"
)


def _request(action_id: str, horizon: int, requests: object, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "horizon_ticks": horizon,
        "max_active": 2,
        "requests": requests,
    }
    values.update(overrides)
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


def test_r14_batch_discovery_and_a_bad_row_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter14 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_14")
    assert chapter14.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    duplicate = _request(
        "duplicate",
        4,
        (
            {"request_id": "A", "arrival_tick": 0, "output_tokens": 1},
            {"request_id": "A", "arrival_tick": 1, "output_tokens": 1},
        ),
    )
    decreasing = _request(
        "decreasing",
        4,
        (
            {"request_id": "B", "arrival_tick": 1, "output_tokens": 1},
            {"request_id": "A", "arrival_tick": 0, "output_tokens": 1},
        ),
    )
    malformed = _request("malformed", 4, ({"request_id": "A", "arrival_tick": 0},))
    rejected = (
        application.coordinator.submit("session-a", duplicate),
        application.coordinator.submit("session-a", decreasing),
        application.coordinator.submit("session-a", malformed),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.batch_handler.calls == 0
    assert application.memory_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r14_batch_replays_and_exports_the_reference_trace() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", 4, _REFERENCE))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "total_emitted").value == 7
    assert _scalar(primary, "peak_active").value == 2
    ticks = {item.output_id: item for item in primary.result.outputs}["tick_trace"].table
    requests = {item.output_id: item for item in primary.result.outputs}["request_trace"].table
    assert ticks is not None and requests is not None
    assert [tuple(cell.value for cell in row) for row in ticks.rows] == [
        (2, 2, 1),
        (1, 2, 0),
        (0, 2, 2),
        (1, 1, 1),
    ]
    assert [row[0].value for row in requests.rows] == [3, 3, 3, 3]
    assert [row[1].value for row in requests.rows] == [0, 0, 1, 3]
    assert [row[3].value for row in requests.rows] == [2, 0, 2, 3]
    assert application.batch_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", 4, _REFERENCE))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.batch_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    short = application.coordinator.submit("session-a", _request("short", 2, _REFERENCE))
    empty = application.coordinator.submit("session-a", _request("empty", 2, ()))
    assert short.state == "succeeded" and empty.state == "succeeded"
    assert _scalar(short, "total_emitted").value == 4
    assert _scalar(short, "peak_active").value == 2
    short_requests = {item.output_id: item for item in short.result.outputs}["request_trace"].table
    assert short_requests is not None
    assert [row[0].value for row in short_requests.rows] == [2, 3, 2, 1]
    assert short_requests.rows[3][1].state == "unavailable"
    assert short_requests.rows[3][1].reason_code == "not_reached"
    assert short_requests.rows[0][3].state == "unavailable"
    assert _scalar(empty, "total_emitted").value == 0
    assert _scalar(empty, "peak_active").value == 0
    empty_ticks = {item.output_id: item for item in empty.result.outputs}["tick_trace"].table
    assert empty_ticks is not None
    assert [tuple(cell.value for cell in row) for row in empty_ticks.rows] == [(0, 0, 0), (0, 0, 0)]
    assert application.batch_handler.calls == 3
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "continuous_batching_simulation"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(336, 338), (336, 338)]
    assert provenance.source_refs[0].section_label == "C14-A05"
    assert provenance.source_refs[1].section_label == "Chapter 14 section 4"
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C14-A05" in text and "336" in text and "338" in text
    assert "FIFO" in text and "supplementary" in text
    assert "Emitted tokens are 7." in text and "request digest" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch14.continuous_batching_simulation_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == _FULL
    short_check = [
        check
        for check in short.result.checks
        if check.check_id == "ch14.continuous_batching_simulation_required_outputs"
    ]
    assert short_check[0].status == "pass"
    assert short_check[0].evidence_reference is not None
    assert short_check[0].evidence_reference.startswith("4|2|")
    exported_text = _export(application, primary.run_id, "exports/session-a/continuous-batch.json")
    assert _FULL in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.batch_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-batch.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.batch_handler.calls == 3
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
