"""Packaged catalog, coordinator, and export for induction pattern completion."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch03.induction_pattern_completion"


def _request(action_id: str, tokens: list[int]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"tokens": tokens},
    )


def test_r05_induction_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert _EXPERIMENT in [item.experiment_id for item in discovered]
    chapter3 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_03")
    assert _EXPERIMENT in chapter3.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", []))
    over_limit = application.coordinator.submit("session-a", _request("long", [1] * 17))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.induction_handler.calls == 0
    assert application.checkpoint_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_induction_submit_replays_and_exports_match_and_absence() -> None:
    application = compose()
    committed = application.coordinator.submit(
        "session-a",
        _request("pattern", [1, 2, 1, 2, 1, 3, 1]),
    )
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    evidence = outputs["match_evidence"].table
    candidates = outputs["candidates"].table
    selection = outputs["selection"].table
    assert evidence is not None and candidates is not None and selection is not None
    assert [row[0].value for row in evidence.rows] == [0, 2, 4]
    assert [row[1].value for row in evidence.rows] == [1, 3, 5]
    assert [row[2].value for row in evidence.rows] == [2, 2, 3]
    assert [(row[0].value, row[1].value, row[2].value) for row in candidates.rows] == [
        (2, 2, 2),
        (3, 1, 4),
    ]
    assert selection.rows[0][0].value == 3
    assert selection.rows[0][1].value == 2
    assert application.induction_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit(
        "session-a",
        _request("pattern", [1, 2, 1, 2, 1, 3, 1]),
    )
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.induction_handler.calls == 1
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_induction_pattern_completion"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [76, 77]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [77, 77]
    text = " ".join(provenance.limitations)
    assert "Recency selects" in text
    assert "Frequency selects" in text
    assert "no_match" in text
    assert "request digest" in text
    assert "Figure 3.7" in text
    assert "Sequence length is 7." in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch03.induction_pattern_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/induction-pattern.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert "NaN" not in body and "Infinity" not in body

    absent = application.coordinator.submit("session-a", _request("none", [2, 3, 1]))
    assert absent.state == "succeeded" and absent.result is not None
    absent_outputs = {item.output_id: item for item in absent.result.outputs}
    absent_evidence = absent_outputs["match_evidence"].table
    absent_candidates = absent_outputs["candidates"].table
    absent_selection = absent_outputs["selection"].table
    absent_status = absent_outputs["status"].table
    assert absent_evidence is not None and absent_evidence.rows == ()
    assert absent_candidates is not None and absent_candidates.rows == ()
    assert absent_selection is not None and absent_status is not None
    cells = (*absent_selection.rows[0], absent_status.rows[0][0])
    assert all(cell.value is None and cell.reason_code == "no_match" for cell in cells)
    absent_artifact = application.coordinator.export_run(
        "session-a",
        absent.run_id,
        "exports/session-a/induction-pattern-absent.json",
    )
    absent_body = application.storage.read(absent_artifact.storage_key)
    assert absent_body is not None
    absent_text = absent_body.decode("utf-8")
    assert '"reason_code":"no_match"' in absent_text or '"reason_code": "no_match"' in absent_text
    assert '"value":null' in absent_text or '"value": null' in absent_text
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            absent.run_id,
            "exports/stolen-induction-pattern.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.induction_handler.calls == 2
