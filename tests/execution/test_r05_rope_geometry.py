"""Packaged catalog, coordinator, and export for RoPE relative-position scores."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch02.rope_relative_position"


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "u": [1, 0],
        "v": [0, 1],
        "query_position": 1,
        "key_position": 0,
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


def test_r05_rope_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert _EXPERIMENT in [item.experiment_id for item in discovered]
    chapter2 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_02")
    assert _EXPERIMENT in chapter2.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("odd", u=[1, 0, 0]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.rope_handler.calls == 0
    assert application.attention_handler.calls == 0
    assert application.multi_head_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_rope_submit_replays_and_exports_the_signed_offset() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("rope"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    assert outputs["position_offset"].scalar is not None
    assert outputs["vector_width"].scalar is not None
    assert outputs["frequency_count"].scalar is not None
    assert outputs["position_offset"].scalar.value == -1
    assert outputs["vector_width"].scalar.value == 2
    assert outputs["frequency_count"].scalar.value == 1
    rotated = outputs["rotated_query"].table
    frequencies = outputs["frequencies"].table
    assert rotated is not None and frequencies is not None
    assert len(rotated.rows) == 2
    assert len(frequencies.rows) == 1
    assert outputs["absolute_position_score"].scalar is not None
    assert outputs["relative_position_score"].scalar is not None
    assert isinstance(outputs["absolute_position_score"].scalar.value, float)
    assert isinstance(outputs["relative_position_score"].scalar.value, float)
    assert application.rope_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("rope"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.rope_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_rope_relative_position"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].printed_pages.start == 38
    assert provenance.source_refs[0].printed_pages.end == 43
    assert provenance.source_refs[0].section_label == "C02-M04/M05 Chapter 2 §4 Figures 2.7-2.8 RoPE"
    text = " ".join(provenance.limitations)
    assert "10000" in text
    assert "q-p" in text
    assert "(2r, 2r+1)" in text
    assert "Common-shift invariance" in text
    assert "1e-12" in text
    passed = [check for check in committed.result.checks if check.check_id == "ch02.rope_required_outputs"]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/rope.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert "NaN" not in body and "Infinity" not in body
    assert "-1" in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-rope.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.rope_handler.calls == 1
    assert application.storage.publish_count == 1
