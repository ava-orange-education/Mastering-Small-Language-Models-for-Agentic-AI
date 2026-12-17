"""Packaged catalog, coordinator, replay, and export for ranking metrics."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch17.retrieval_ranking_metrics"
_QUERIES = (
    {"query_id": "q1", "retrieved_ids": ["x", "a", "a", "b", "y", "c"], "relevant_ids": ["a", "b", "c", "d"]},
    {"query_id": "q2", "retrieved_ids": ["z", "z"], "relevant_ids": ["z"]},
    {"query_id": "q3", "retrieved_ids": ["x", "y", "w", "v", "u", "a"], "relevant_ids": ["a"]},
    {"query_id": "q4", "retrieved_ids": ["p"], "relevant_ids": []},
)


def _request(action_id: str, cutoff: object, queries: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"k": cutoff, "queries": queries},
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r17_ranking_discovery_and_a_bad_tail_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter17 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_17")
    assert chapter17.experiment_ids[1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = (
        application.coordinator.submit(
            "session-a",
            _request("tail", 1, ({"query_id": "q", "retrieved_ids": ["a", "a.b"], "relevant_ids": ["a"]},)),
        ),
        application.coordinator.submit(
            "session-a",
            _request("duplicate", 5, ({"query_id": "q", "retrieved_ids": ["a"], "relevant_ids": ["a", "a"]},)),
        ),
        application.coordinator.submit("session-a", _request("empty", 5, ())),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.retrieval_handler.calls == 0
    assert application.adherence_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r17_ranking_replays_and_exports_unavailable_recall() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", 5, _QUERIES))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "cutoff").value == 5
    assert _scalar(primary, "query_count").value == 4
    assert _scalar(primary, "mean_reciprocal_rank").value == 3 / 8
    table = {item.output_id: item for item in primary.result.outputs}["queries"].table
    assert table is not None
    assert [row[0].value for row in table.rows] == [3, 1, 0, 0]
    assert [row[2].value for row in table.rows] == [0.6, 0.2, 0.0, 0.0]
    assert table.rows[0][3].value == 0.75
    assert table.rows[3][3].state == "unavailable"
    assert table.rows[3][3].reason_code == "zero_relevant_items"
    assert table.rows[2][4].state == "unavailable"
    assert table.rows[0][4].value == 2
    assert [row[5].value for row in table.rows] == [0.5, 1.0, 0.0, 0.0]
    assert application.retrieval_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", 5, _QUERIES))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.retrieval_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "retrieval_ranking_metrics"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(406, 406), (414, 414)]
    assert [ref.section_label for ref in provenance.source_refs] == ["C17-M02", "solved exercise"]
    text = " ".join(provenance.limitations)
    assert "C17-M02" in text and "406" in text and "414" in text and "supplementary" in text
    assert "Cutoff is 5." in text
    assert "Query count is 4." in text
    assert "MRR is 0.375." in text
    assert "empty relevant set" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch17.retrieval_ranking_metrics_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference is not None
    assert passed[0].evidence_reference.startswith("5|4|0.375|q1:x,a,b,y,c:3:4:0.6:0.75:2:0.5;")
    assert "zero_relevant_items" in passed[0].evidence_reference
    exported = _export(application, primary.run_id, "exports/session-a/ranking-metrics.json")
    assert '"state":"unavailable"' in exported
    assert "zero_relevant_items" in exported
    assert application.retrieval_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-ranking.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.retrieval_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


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
