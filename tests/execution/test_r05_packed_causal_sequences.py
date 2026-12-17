"""Packaged catalog, coordinator, replay, and export for packed causal sequences."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch04.packed_causal_sequences"
_SEQUENCES = [[1, 2, 3], [4, 5], [6]]


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "sequences": _SEQUENCES,
        "block_length": 8,
        "pad_id": 0,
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


def test_r05_packed_discovery_and_invalid_input_do_not_run() -> None:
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
    rejected = application.coordinator.submit("session-a", _request("empty-inner", sequences=[[]]))
    over_limit = application.coordinator.submit("session-a", _request("long", block_length=9, sequences=[[1]]))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.packed_handler.calls == 0
    assert application.schedule_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_packed_submit_replays_and_exports_blocks_and_absence() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("pack"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    tokens = outputs["packed_tokens"].table
    mask = outputs["attention_mask"].table
    assert tokens is not None and mask is not None
    assert len(tokens.rows) == 8
    assert len(mask.rows) == 64
    assert [row[2].value for row in tokens.rows] == [1, 2, 3, 4, 5, 6, 0, 0]
    assert [row[3].value for row in tokens.rows] == [0, 1, 2, 0, 1, 0, 0, 0]
    assert [row[4].value for row in tokens.rows] == [0, 0, 0, 1, 1, 2, -1, -1]
    assert [row[5].value for row in tokens.rows] == [2, 3, -100, 5, -100, -100, -100, -100]
    assert all(cell.value in {0, 1} for row in mask.rows for cell in row[3:4])
    assert outputs["real_tokens"].scalar is not None and outputs["real_tokens"].scalar.value == 6
    assert outputs["padding_slots"].scalar is not None and outputs["padding_slots"].scalar.value == 2
    assert outputs["valid_targets"].scalar is not None and outputs["valid_targets"].scalar.value == 3
    assert outputs["block_count"].scalar is not None and outputs["block_count"].scalar.value == 1
    assert application.packed_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("pack"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.packed_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_packed_causal_sequences"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [104, 104]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [106, 106]
    assert provenance.source_refs[1].code_ids == ("Code 4.6.py",)
    text = " ".join(provenance.limitations)
    assert "C04-W05" in text
    assert "Code 4.6.py" in text
    assert "greedily" in text
    assert "1 for permitted" in text
    assert "segment -1" in text
    assert "already shifted" in text
    assert "longer than L" in text
    assert "request digest" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch04.packed_causal_sequences_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/packed-causal-sequences.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.normalized_parameters["token_ids"] == [1, 2, 3, 4, 5, 6]
    assert exported.normalized_parameters["sequence_lengths"] == [3, 2, 1]
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body
    assert "-100" in body and "-1" in body

    empty = application.coordinator.submit("session-a", _request("none", sequences=[]))
    assert empty.state == "succeeded" and empty.result is not None
    empty_outputs = {item.output_id: item for item in empty.result.outputs}
    assert empty_outputs["packed_tokens"].table is not None
    assert empty_outputs["packed_tokens"].table.rows == ()
    assert empty_outputs["attention_mask"].table is not None
    assert empty_outputs["attention_mask"].table.rows == ()
    assert empty_outputs["block_count"].scalar is not None
    assert empty_outputs["block_count"].scalar.value == 0
    empty_artifact = application.coordinator.export_run(
        "session-a",
        empty.run_id,
        "exports/session-a/packed-causal-sequences-empty.json",
    )
    empty_body = application.storage.read(empty_artifact.storage_key)
    assert empty_body is not None
    empty_text = empty_body.decode("utf-8")
    empty_export = ExportEnvelope.model_validate(json.loads(empty_text))
    assert empty_export.normalized_parameters["token_ids"] == []
    assert empty_export.normalized_parameters["sequence_lengths"] == []
    assert empty_export.provenance == empty.result.provenance
    assert "NaN" not in empty_text and "Infinity" not in empty_text
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            empty.run_id,
            "exports/stolen-packed-sequences.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.packed_handler.calls == 2
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
