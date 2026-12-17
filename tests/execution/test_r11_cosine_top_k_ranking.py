"""Packaged catalog, coordinator, replay, and export for cosine ranking."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch11.cosine_top_k_ranking"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "query": [1, 0],
        "candidate_ids": ["tilted", "aligned_b", "opposite", "aligned_a", "orthogonal"],
        "candidate_vectors": [[3, 4], [2, 0], [-1, 0], [1, 0], [0, 2]],
        "k": 5,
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


def _scalar(run: object, output_id: str) -> int:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None
    return scalar.value


def _ranking(run: object) -> list[tuple[int, str, float]]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}["ranking"].table
    assert table is not None
    return [
        (row[0].value, row[1].reason_code, row[2].value)
        for row in table.rows
    ]


def _export(application: object, session_id: str, run_id: str, name: str) -> str:
    artifact = application.coordinator.export_run(  # type: ignore[attr-defined]
        session_id,
        run_id,
        f"exports/{session_id}/{name}.json",
    )
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    return body.decode("utf-8")


def test_r11_cosine_discovery_and_a_zero_query_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert next(item for item in discovered if item.experiment_id == _EXPERIMENT).experiment_version == "0.1.0"
    chapter11 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_11")
    assert chapter11.experiment_ids[1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("zero", query=[0, 0], candidate_ids=[], candidate_vectors=[]),
    )
    unknown = application.coordinator.submit("session-a", _request("wide", k=7))
    assert rejected.state == "rejected" and unknown.state == "rejected"
    assert rejected.result is None and unknown.result is None
    assert application.cosine_handler.calls == 0
    assert application.window_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r11_cosine_replays_and_exports_populated_and_empty_rankings() -> None:
    application = compose()
    populated = application.coordinator.submit("session-a", _request("populated"))
    assert populated.state == "succeeded"
    assert populated.result is not None and populated.resolved_request is not None
    assert [item[1] for item in _ranking(populated)] == [
        "aligned_b",
        "aligned_a",
        "tilted",
        "orthogonal",
        "opposite",
    ]
    assert _ranking(populated)[0][2] == 1.0
    assert math.isclose(_ranking(populated)[2][2], 0.6, rel_tol=1e-12, abs_tol=1e-12)
    assert _ranking(populated)[-1][2] == -1.0
    assert _scalar(populated, "candidate_count") == 5
    assert _scalar(populated, "scored_count") == 5
    assert _scalar(populated, "returned_count") == 5
    assert application.cosine_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("populated"))
    assert replay.run_id == populated.run_id
    assert replay.result == populated.result
    assert application.cosine_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = populated.result.provenance
    assert provenance.evidence_scope == "cosine_top_k_ranking"
    assert provenance.resolved_inputs_digest == populated.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(255, 255), (254, 258)]
    assert provenance.source_refs[0].section_label == "C11-M01"
    assert provenance.source_refs[1].section_label == "C11-M02"
    text = " ".join(provenance.limitations)
    assert "C11-M01" in text and "C11-M02" in text and "255" in text and "254" in text
    assert "supplementary" in text and "binary64" in text and "declaration order" in text
    assert "request digest" in text and "Query is 1,0." in text
    passed = [
        check
        for check in populated.result.checks
        if check.check_id == "ch11.cosine_top_k_ranking_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("candidate identity, exhaustive scoring counts")
    empty = application.coordinator.submit(
        "session-a",
        _request("empty", candidate_ids=[], candidate_vectors=[]),
    )
    assert empty.state == "succeeded" and empty.result is not None
    assert _ranking(empty) == []
    assert _scalar(empty, "candidate_count") == 0
    assert _scalar(empty, "scored_count") == 0
    assert _scalar(empty, "returned_count") == 0
    for name, run in {"populated": populated, "empty": empty}.items():
        assert run.result is not None
        exported_text = _export(application, "session-a", run.run_id, name)
        exported = ExportEnvelope.model_validate(json.loads(exported_text))
        assert exported.provenance == run.result.provenance
        assert exported.results.outputs == run.result.outputs
        assert "NaN" not in exported_text and "Infinity" not in exported_text
        assert _finite(exported_text)
    assert "aligned_b" in _export(application, "session-a", populated.run_id, "populated-again")
    assert application.cosine_handler.calls == 2
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            populated.run_id,
            "exports/stolen-ranking.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.cosine_handler.calls == 2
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
