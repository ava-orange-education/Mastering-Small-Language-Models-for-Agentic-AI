"""Packaged catalog, coordinator, and export for checkpoint scoring."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch03.checkpoint_scoring_comparison"


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "steps": [0, 10, 30, 60],
        "substeps": 4,
        "correct_substeps": [[1, 1], [2, 2], [3, 3], [4, 4]],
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


def test_r05_checkpoint_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert _EXPERIMENT in [item.experiment_id for item in discovered]
    assert discovered[-1].experiment_version == "0.1.0"
    chapter3 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_03")
    assert _EXPERIMENT in chapter3.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("repeated", steps=[0, 0, 30, 60]),
    )
    over_limit = application.coordinator.submit(
        "session-a",
        _request("over-work", steps=[0, 1, 2, 3], substeps=1, correct_substeps=[[0, 0, 0, 0]] * 4),
    )
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.checkpoint_handler.calls == 0
    assert application.feature_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_checkpoint_submit_replays_and_exports_the_signed_changes() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("checkpoints"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    counts = outputs["correct_counts"].table
    scores = outputs["checkpoint_scores"].table
    changes = outputs["adjacent_changes"].table
    assert counts is not None and scores is not None and changes is not None
    assert len(counts.rows) == 8 and len(scores.rows) == 4 and len(changes.rows) == 3
    assert [row[2].value for row in scores.rows] == [2, 4, 6, 8]
    assert [row[3].value for row in scores.rows] == [8, 8, 8, 8]
    assert [row[4].value for row in scores.rows] == [0, 0, 0, 2]
    assert [row[5].value for row in scores.rows] == [2, 2, 2, 2]
    partial = [row[2].value for row in changes.rows]
    exact = [row[3].value for row in changes.rows]
    assert partial == [0.25, 0.25, 0.25]
    assert exact == [0.0, 0.0, 1.0]
    assert [(row[0].value, row[1].value) for row in changes.rows] == [(0, 10), (10, 30), (30, 60)]
    assert all(isinstance(value, float) and math.isfinite(value) for value in (*partial, *exact))
    assert application.checkpoint_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("checkpoints"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.checkpoint_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_checkpoint_scoring_comparison"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [64, 75]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [66, 76]
    text = " ".join(provenance.limitations)
    assert "Item columns stay aligned" in text
    assert "N * S" in text
    assert "exact-match proxy" in text
    assert "same supplied outcomes" in text
    assert "request digest" in text
    assert "Figure 3.6" in text
    assert "Checkpoint count is 4." in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch03.checkpoint_scoring_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/checkpoint-scoring.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert "0.25" in body and "NaN" not in body and "Infinity" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-checkpoint-scoring.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.checkpoint_handler.calls == 1
    assert application.storage.publish_count == 1
