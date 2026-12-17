"""Packaged catalog, coordinator, replay, and export for synthetic streams."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch14.synthetic_stream_metrics"
_REFERENCE = (
    {"timestamp_ms": 105, "kind": "metadata"},
    {"timestamp_ms": 108, "kind": "heartbeat"},
    {"timestamp_ms": 112, "kind": "token"},
    {"timestamp_ms": 142, "kind": "token"},
    {"timestamp_ms": 177, "kind": "token"},
)


def _request(action_id: str, events: object, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "submission_ms": 100,
        "close_ms": 190,
        "events": events,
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


def _count(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar.value


def _cell(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    assert table is not None and len(table.rows) == 1
    return table.rows[0][0]


def test_r14_stream_discovery_and_a_bad_event_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter14 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_14")
    assert chapter14.experiment_ids[0] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    unknown = _request("unknown", ({"timestamp_ms": 112, "kind": "done"},))
    decreasing = _request(
        "decreasing",
        (
            {"timestamp_ms": 142, "kind": "token"},
            {"timestamp_ms": 112, "kind": "token"},
        ),
    )
    outside = _request("outside", ({"timestamp_ms": 99, "kind": "token"},))
    rejected = (
        application.coordinator.submit("session-a", unknown),
        application.coordinator.submit("session-a", decreasing),
        application.coordinator.submit("session-a", outside),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.stream_handler.calls == 0
    assert application.feedback_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r14_stream_replays_and_exports_the_reference_timings() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", _REFERENCE))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _count(primary, "line_count") == 5
    assert _count(primary, "token_count") == 3
    assert _count(primary, "close_duration") == 90
    assert _cell(primary, "time_to_first_line").value == 5
    assert _cell(primary, "time_to_first_token").value == 12
    assert _cell(primary, "time_to_final_token").value == 77
    intervals = {item.output_id: item for item in primary.result.outputs}["inter_token_intervals"]
    assert intervals.table is not None
    assert [row[0].value for row in intervals.table.rows] == [30, 35]
    assert application.stream_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", _REFERENCE))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.stream_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    empty = application.coordinator.submit("session-a", _request("empty", ()))
    single = application.coordinator.submit(
        "session-a",
        _request("single", ({"timestamp_ms": 112, "kind": "token"},)),
    )
    assert empty.state == "succeeded" and single.state == "succeeded"
    assert _count(empty, "line_count") == 0 and _count(empty, "close_duration") == 90
    assert _cell(empty, "time_to_first_line").state == "unavailable"
    assert _cell(empty, "time_to_first_line").reason_code == "no_events"
    assert _cell(empty, "time_to_first_token").reason_code == "no_tokens"
    assert _cell(empty, "time_to_final_token").reason_code == "no_tokens"
    empty_intervals = {item.output_id: item for item in empty.result.outputs}["inter_token_intervals"]
    assert empty_intervals.table is not None and empty_intervals.table.rows == ()
    assert _cell(single, "time_to_first_token").value == 12
    assert _cell(single, "time_to_final_token").value == 12
    single_intervals = {item.output_id: item for item in single.result.outputs}["inter_token_intervals"]
    assert single_intervals.table is not None and single_intervals.table.rows == ()
    assert application.stream_handler.calls == 3
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "synthetic_stream_metrics"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(331, 332), (336, 336), (341, 342)]
    assert provenance.source_refs[0].section_label == "C14-M01"
    assert provenance.source_refs[1].section_label == "Figure 14.4"
    assert provenance.source_refs[2].section_label == "C14-A08"
    assert provenance.source_refs[2].code_ids == ("Code 14.1.py",)
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C14-M01" in text and "331" in text and "332" in text
    assert "Figure 14.4" in text and "336" in text
    assert "C14-A08" in text and "Code 14.1.py" in text and "341" in text
    assert "supplementary" in text and "request digest" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch14.synthetic_stream_metrics_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == "5|3|5|12|77|90|30,35"
    empty_check = [
        check
        for check in empty.result.checks
        if check.check_id == "ch14.synthetic_stream_metrics_required_outputs"
    ]
    assert empty_check[0].status == "pass"
    assert empty_check[0].evidence_reference == "0|0|no_events|no_tokens|no_tokens|90|"
    exported_text = _export(application, primary.run_id, "exports/session-a/synthetic-stream.json")
    assert "5|3|5|12|77|90|30,35" in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.stream_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-stream.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.stream_handler.calls == 3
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
