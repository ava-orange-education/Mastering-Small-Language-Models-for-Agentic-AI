"""Packaged catalog, coordinator, and export for causal self-attention."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch02.single_head_causal_self_attention"


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "x": [[1, 0], [0, 1]],
        "w_q": [[0, 0, 0, 0], [1, 1, 1, 1]],
        "w_k": [[1, 1, 1, 1], [0, 0, 0, 0]],
        "w_v": [[4, 7], [2, 5]],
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


def test_r05_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert [item.experiment_id for item in discovered].count(_EXPERIMENT) == 1
    chapter2 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_02")
    assert chapter2.experiment_ids == (
        _EXPERIMENT,
        "ch02.multi_head_causal_self_attention",
        "ch02.rope_relative_position",
        "ch02.token_row_normalization",
        "ch02.position_wise_relu_ffn",
        "ch02.pre_norm_transformer_cell",
        "ch02.kv_cache_attention_parity",
    )
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("ragged", x=[[1, 0], [0]]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.attention_handler.calls == 0
    assert application.handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_explicit_submit_exports_the_finite_causal_tables() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("attention"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    assert outputs["key_dimension"].scalar is not None
    assert outputs["value_dimension"].scalar is not None
    assert outputs["key_dimension"].scalar.value == 4
    assert outputs["value_dimension"].scalar.value == 2
    mask = outputs["causal_mask"].table
    output = outputs["attention_output"].table
    assert mask is not None and output is not None
    assert [row[2].value for row in mask.rows] == [1, 0, 1, 1]
    assert [row[2].value for row in output.rows[:2]] == [4.0, 7.0]
    assert application.attention_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("attention"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.attention_handler.calls == 1
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_single_head_causal_self_attention"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].printed_pages.start == 23
    assert provenance.source_refs[0].printed_pages.end == 35
    assert provenance.source_refs[1].printed_pages.start == 44
    assert provenance.source_refs[1].correction_ids == ("PC-029", "PC-044")
    text = " ".join(provenance.limitations)
    assert "j <= i" in text
    assert "exactly zero" in text
    assert "1e-12" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch02.causal_attention_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/attention.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert "NaN" not in body and "Infinity" not in body
    assert "PC-029" in body and "PC-044" in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-attention.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.attention_handler.calls == 1
    assert application.storage.publish_count == 1
