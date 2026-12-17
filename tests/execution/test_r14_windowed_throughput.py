"""Packaged catalog, coordinator, replay, and export for windowed throughput."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch14.windowed_token_throughput"


def _request(
    action_id: str,
    start: int,
    end: int,
    requests: object,
    **overrides: object,
) -> RunRequest:
    rows = [
        {"request_id": request_id, "emissions": list(emissions)}
        for request_id, emissions in requests  # type: ignore[union-attr]
    ]
    values: dict[str, object] = {
        "window_start_ms": start,
        "window_end_ms": end,
        "requests": rows,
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


def test_r14_throughput_discovery_and_a_bad_window_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter14 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_14")
    assert chapter14.experiment_ids[1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    equal = _request("equal", 100, 100, ())
    duplicate = _request("duplicate", 0, 3000, (("A", (0,)), ("A", (1,))))
    decreasing = _request("decreasing", 0, 3000, (("A", (150, 100)),))
    rejected = (
        application.coordinator.submit("session-a", equal),
        application.coordinator.submit("session-a", duplicate),
        application.coordinator.submit("session-a", decreasing),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.throughput_handler.calls == 0
    assert application.stream_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r14_throughput_replays_and_exports_the_reference_rate() -> None:
    application = compose()
    wide = (
        ("A", (0, 500, 1000, 1500, 2000, 2500)),
        ("B", (50, 350, 650, 950, 1250, 1550, 1850, 2150, 2450)),
    )
    primary = application.coordinator.submit("session-a", _request("primary", 0, 3000, wide))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    duration = _scalar(primary, "duration_ms")
    tokens = _scalar(primary, "token_count")
    rate = _scalar(primary, "tokens_per_second")
    assert duration.unit == "ms" and duration.value == 3000
    assert tokens.unit == "count" and tokens.value == 15
    assert rate.unit == "tokens/s" and rate.value == 5.0
    counts = {item.output_id: item for item in primary.result.outputs}["request_counts"]
    assert counts.table is not None
    assert [row[0].value for row in counts.table.rows] == [6, 9]
    assert application.throughput_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", 0, 3000, wide))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.throughput_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    edges = application.coordinator.submit(
        "session-a",
        _request(
            "edges",
            100,
            200,
            (("A", (99, 100, 150, 200, 201)), ("B", (100, 100, 199))),
        ),
    )
    empty = application.coordinator.submit("session-a", _request("empty", 0, 3000, ()))
    assert edges.state == "succeeded" and empty.state == "succeeded"
    assert _scalar(edges, "token_count").value == 5
    assert _scalar(edges, "tokens_per_second").value == 50.0
    edge_counts = {item.output_id: item for item in edges.result.outputs}["request_counts"]
    assert edge_counts.table is not None
    assert [row[0].value for row in edge_counts.table.rows] == [2, 3]
    assert _scalar(empty, "token_count").value == 0
    assert _scalar(empty, "tokens_per_second").value == 0.0
    assert _scalar(empty, "tokens_per_second").unit == "tokens/s"
    empty_counts = {item.output_id: item for item in empty.result.outputs}["request_counts"]
    assert empty_counts.table is not None and empty_counts.table.rows == ()
    assert application.throughput_handler.calls == 3
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "windowed_token_throughput"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(337, 337)]
    assert provenance.source_refs[0].section_label == "C14-M03"
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C14-M03" in text and "337" in text
    assert "half-open" in text and "supplementary" in text
    assert "5.0 tokens/s" in text and "request digest" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch14.windowed_token_throughput_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == "3000|15|5.0|A:6,B:9"
    empty_check = [
        check
        for check in empty.result.checks
        if check.check_id == "ch14.windowed_token_throughput_required_outputs"
    ]
    assert empty_check[0].status == "pass"
    assert empty_check[0].evidence_reference == "3000|0|0.0|"
    exported_text = _export(application, primary.run_id, "exports/session-a/windowed-throughput.json")
    assert "3000|15|5.0|A:6,B:9" in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.throughput_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-throughput.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.throughput_handler.calls == 3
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
