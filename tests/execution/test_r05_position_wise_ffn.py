"""Packaged catalog, coordinator, and export for the position-wise ReLU network."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch02.position_wise_relu_ffn"


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "x": [[1, 2], [-2, -1]],
        "w1": [[1, -2, 0], [2, 1, -1]],
        "b1": [-1, 1, 1],
        "w2": [[2, -1], [-1, 3], [4, 2]],
        "b2": [1, -2],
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


def test_r05_ffn_discovery_and_invalid_input_do_not_run() -> None:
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
    rejected = application.coordinator.submit("session-a", _request("ragged", x=[[1, 2], [0]]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.ffn_handler.calls == 0
    assert application.normalization_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_ffn_submit_replays_and_exports_the_signed_output() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("ffn"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    preactivation = outputs["preactivation"].table
    activation = outputs["activation"].table
    projected = outputs["ffn_output"].table
    assert preactivation is not None and activation is not None and projected is not None
    assert len(preactivation.rows) == 6
    assert len(activation.rows) == 6
    assert len(projected.rows) == 4
    assert outputs["hidden_dimension"].scalar is not None
    assert outputs["model_dimension"].scalar is not None
    assert outputs["hidden_dimension"].scalar.value == 3
    assert outputs["model_dimension"].scalar.value == 2
    assert [row[2].value for row in projected.rows] == [8.0, -3.0, 5.0, 14.0]
    assert application.ffn_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("ffn"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.ffn_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_position_wise_relu_ffn"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].printed_pages.start == 48
    assert provenance.source_refs[0].printed_pages.end == 49
    assert provenance.source_refs[1].printed_pages.start == 52
    assert provenance.source_refs[1].printed_pages.end == 53
    text = " ".join(provenance.limitations)
    assert "broadcast" in text
    assert "independently" in text
    assert "1e-12" in text
    passed = [check for check in committed.result.checks if check.check_id == "ch02.relu_ffn_required_outputs"]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/ffn.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert "-3" in body or "-3.0" in body
    assert "NaN" not in body and "Infinity" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-ffn.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.ffn_handler.calls == 1
    assert application.storage.publish_count == 1
