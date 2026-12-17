"""Packaged catalog, coordinator, and export for multi-head causal self-attention."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch02.multi_head_causal_self_attention"


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "x": [[1, 0], [0, 1]],
        "heads": [
            {"w_q": [[0], [0]], "w_k": [[0], [0]], "w_v": [[2, 4], [6, 8]]},
            {"w_q": [[0], [1]], "w_k": [[1], [0]], "w_v": [[1, 3], [5, 7]]},
        ],
        "w_o": [[1, 0], [0, 1], [1, 0], [0, -1]],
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


def test_r05_multi_head_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert _EXPERIMENT in [item.experiment_id for item in discovered]
    chapter2 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_02")
    assert chapter2.experiment_ids[0] == "ch02.single_head_causal_self_attention"
    assert _EXPERIMENT in chapter2.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("ragged", x=[[1, 0], [0]]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.multi_head_handler.calls == 0
    assert application.attention_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_multi_head_submit_exports_the_finite_tables() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("multi-head"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    assert outputs["head_count"].scalar is not None
    assert outputs["concatenated_dimension"].scalar is not None
    assert outputs["head_count"].scalar.value == 2
    assert outputs["concatenated_dimension"].scalar.value == 4
    assert outputs["model_dimension"].scalar is not None
    assert outputs["model_dimension"].scalar.value == 2
    concatenated = outputs["concatenated_states"].table
    projected = outputs["attention_output"].table
    blocks = outputs["head_feature_blocks"].table
    assert concatenated is not None and projected is not None and blocks is not None
    assert [row[2].value for row in concatenated.rows[:4]] == [2.0, 4.0, 1.0, 3.0]
    assert [row[2].value for row in projected.rows[:2]] == [3.0, 1.0]
    assert [tuple(cell.value for cell in row) for row in blocks.rows] == [(0, 0, 2), (1, 2, 4)]
    assert application.multi_head_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("multi-head"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.multi_head_handler.calls == 1
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_multi_head_causal_self_attention"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].printed_pages.start == 35
    assert provenance.source_refs[0].printed_pages.end == 38
    assert provenance.source_refs[0].section_label == "Chapter 2 §3 Figure 2.6 Multi-head attention"
    text = " ".join(provenance.limitations)
    assert "declared order" in text
    assert "j <= i" in text
    assert "1e-12" in text
    passed = [check for check in committed.result.checks if check.check_id == "ch02.multi_head_required_outputs"]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/multi-head.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert "NaN" not in body and "Infinity" not in body
    assert "Figure 2.6" in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-multi-head.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.multi_head_handler.calls == 1
    assert application.storage.publish_count == 1
