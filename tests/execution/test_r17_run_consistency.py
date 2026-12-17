"""Packaged catalog, coordinator, replay, and export for run consistency."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch17.repeated_run_consistency"
_PAIRS = (
    {"run_a_id": "c", "run_b_id": "a", "similarity_bps": 8000},
    {"run_a_id": "c", "run_b_id": "b", "similarity_bps": 7000},
    {"run_a_id": "b", "run_b_id": "a", "similarity_bps": 9000},
)


def _request(action_id: str, runs: object, pairs: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"task_id": "t1", "run_ids": runs, "pairs": pairs},
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r17_consistency_discovery_and_a_bad_pair_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter17 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_17")
    assert chapter17.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = (
        application.coordinator.submit("session-a", _request("missing", ["a", "b", "c"], _PAIRS[:2])),
        application.coordinator.submit(
            "session-a",
            _request("reversed", ["a", "b"], (_PAIRS[2], {"run_a_id": "a", "run_b_id": "b", "similarity_bps": 1})),
        ),
        application.coordinator.submit("session-a", _request("same", ["a"], (_PAIRS[2],))),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.consistency_handler.calls == 0
    assert application.retrieval_handler.calls == 0
    assert application.adherence_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r17_consistency_replays_and_exports_the_unavailable_score() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", ["a", "b", "c"], _PAIRS))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "run_count").value == 3
    assert _scalar(primary, "pair_count").value == 3
    assert _scalar(primary, "numerator").value == 24000
    assert _scalar(primary, "denominator").value == 30000
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert outputs["consistency"].table.rows[0][0].value == 0.8
    assert [row[0].value for row in outputs["similarities"].table.rows] == [9000, 8000, 7000]
    assert application.consistency_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", ["a", "b", "c"], _PAIRS))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.consistency_handler.calls == 1
    blank = application.coordinator.submit("session-a", _request("blank", [], ()))
    assert blank.state == "succeeded"
    assert _scalar(blank, "run_count").value == 0
    assert _scalar(blank, "pair_count").value == 0
    assert _scalar(blank, "numerator").value == 0
    assert _scalar(blank, "denominator").value == 0
    absent = {item.output_id: item for item in blank.result.outputs}["consistency"].table
    assert absent.rows[0][0].state == "unavailable"
    assert absent.rows[0][0].reason_code == "insufficient_runs"
    assert application.consistency_handler.calls == 2
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "repeated_run_consistency"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(408, 408), (415, 415)]
    assert [ref.section_label for ref in provenance.source_refs] == ["C17-M03", "solved exercise"]
    text = " ".join(provenance.limitations)
    assert "C17-M03" in text and "408" in text and "415" in text and "supplementary" in text
    assert "Task is t1." in text
    assert "Score is 0.8." in text
    assert "Pair count is 3." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch17.repeated_run_consistency_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == "t1|3|3|24000|30000|0.8|a,b:9000;a,c:8000;b,c:7000"
    exported = _export(application, blank.run_id, "exports/session-a/run-consistency.json")
    assert '"state":"unavailable"' in exported
    assert "insufficient_runs" in exported
    assert application.consistency_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            blank.run_id,
            "exports/stolen-consistency.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.consistency_handler.calls == 2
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
