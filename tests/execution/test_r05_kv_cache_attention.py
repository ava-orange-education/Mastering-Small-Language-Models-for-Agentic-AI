"""Packaged catalog, coordinator, and export for KV-cache attention parity."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch02.kv_cache_attention_parity"


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "x": [[1, 0], [0, 1], [1, 1]],
        "w_q": [[1, 0], [0, 1]],
        "w_k": [[1, 0], [0, 1]],
        "w_v": [[2], [5]],
        "prefix_length": 1,
        "rope": True,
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


def test_r05_kv_cache_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert _EXPERIMENT in [item.experiment_id for item in discovered]
    chapter2 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_02")
    assert chapter2.experiment_ids[-1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("short", x=[[1, 0]]))
    over_limit = application.coordinator.submit(
        "session-a",
        _request(
            "over-work",
            x=[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
            w_q=[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            w_k=[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            w_v=[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
            prefix_length=1,
            rope=True,
        ),
    )
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.kv_parity_handler.calls == 0
    assert application.cell_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_kv_cache_submit_replays_and_exports_the_comparison() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("parity"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    full = outputs["full_output"].table
    cached = outputs["cached_output"].table
    weights = outputs["full_weights"].table
    permissions = outputs["causal_permissions"].table
    lengths = outputs["cache_lengths"].table
    projections = outputs["projection_rows"].table
    assert full is not None and cached is not None and weights is not None
    assert permissions is not None and lengths is not None and projections is not None
    assert len(full.rows) == 3 and len(cached.rows) == 3
    assert [row[1].value for row in lengths.rows] == [1, 2, 3]
    assert all(type(row[2].value) is int for row in permissions.rows)
    forbidden = [row[2].value for row in weights.rows if row[1].value > row[0].value]
    assert forbidden == [0.0, 0.0, 0.0]
    difference = outputs["max_abs_difference"].scalar
    assert difference is not None and isinstance(difference.value, float) and math.isfinite(difference.value)
    assert application.kv_parity_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("parity"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.kv_parity_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_kv_cache_attention_parity"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [43, 23, 38]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [52, 35, 43]
    text = " ".join(provenance.limitations)
    assert "Prefix length is 1." in text
    assert "RoPE is enabled." in text
    assert "0 through n-1" in text
    assert "1e-12" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch02.kv_cache_attention_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/kv-cache-attention.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert "NaN" not in body and "Infinity" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-kv-cache.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.kv_parity_handler.calls == 1
    assert application.storage.publish_count == 1
