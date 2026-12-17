"""Packaged catalog, coordinator, and export for the GQA comparison."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch01.gqa_swa_comparison"


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "batch": 1,
        "layers": 12,
        "query_heads": 16,
        "kv_heads": 4,
        "head_dim": 64,
        "bytes_per_element": 2,
        "sequence_length": 512,
        "window_size": 128,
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


def test_r04_discovery_and_invalid_grouping_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert discovered[0].limits.product_parameter_keys == (
        "layers",
        "kv_heads",
        "head_dim",
        "batch",
        "cached_tokens",
        "bytes_per_element",
    )
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("grouping", kv_heads=6))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.gqa_handler.calls == 0
    assert application.handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r04_explicit_submit_replay_and_scoped_export() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("compare"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    values = {item.output_id: item.scalar.value for item in committed.result.outputs if item.scalar}
    units = {item.output_id: item.scalar.unit for item in committed.result.outputs if item.scalar}
    assert values["full_mha_payload_bytes"] == 25_165_824
    assert values["full_mha_payload_mib"] == 24.0
    assert values["full_mha_causal_pairs"] == 131_328
    assert values["full_gqa_payload_bytes"] == 6_291_456
    assert values["full_gqa_payload_mib"] == 6.0
    assert values["full_gqa_causal_pairs"] == 131_328
    assert values["windowed_gqa_payload_bytes"] == 1_572_864
    assert values["windowed_gqa_payload_mib"] == 1.5
    assert values["windowed_gqa_causal_pairs"] == 57_408
    assert units["full_mha_payload_bytes"] == "bytes"
    assert units["windowed_gqa_payload_mib"] == "MiB"
    assert units["windowed_gqa_causal_pairs"] == "pairs"
    assert application.gqa_handler.calls == 1
    assert application.handler.calls == 0
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("compare"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.gqa_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "analytical_gqa_swa_comparison"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].section_label == "C01-M04 GQA and sliding-window attention"
    assert provenance.source_refs[0].printed_pages.start == 5
    assert provenance.source_refs[0].printed_pages.end == 6
    text = " ".join(provenance.limitations)
    assert "uniform GQA" in text
    assert "includes the current token" in text
    assert "ideal eviction" in text
    assert committed.resolved_request.parameters["sequence_length"] == 512
    assert committed.resolved_request.parameters["window_size"] == 128
    assert committed.resolved_request.parameters["kv_heads"] == 4
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch01.gqa_swa_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/gqa.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert "25165824" in body
    assert "57408" in body
    assert "C01-M04 GQA and sliding-window attention" in body
    assert "resources/" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run("session-b", committed.run_id, "exports/stolen-gqa.json")
    assert denied.value.code == "POLICY_DENIED"
    assert application.gqa_handler.calls == 1
    assert application.storage.publish_count == 1
