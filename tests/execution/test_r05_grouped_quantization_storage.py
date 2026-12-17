"""Packaged catalog, coordinator, replay, and export for grouped storage."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch05.grouped_quantization_storage"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "rows": 2,
        "cols": 5,
        "group_width": 3,
        "bits": 3,
        "scale_bytes": 2,
        "zero_point_bytes": 1,
        "baseline_bytes_per_weight": 2,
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


def _value(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    assert result is not None
    outputs = {item.output_id: item for item in result.outputs}
    scalar = outputs[output_id].scalar
    assert scalar is not None
    return scalar.value


def test_r05_storage_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    match = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert match.experiment_version == "0.1.0"
    chapter5 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_05")
    assert _EXPERIMENT in chapter5.experiment_ids
    assert "ch05.scalar_affine_quantization" in chapter5.experiment_ids
    assert "ch05.symmetric_granularity_comparison" in chapter5.experiment_ids
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", rows=0))
    over_limit = application.coordinator.submit("session-a", _request("wide", group_width=9))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.grouped_storage_handler.calls == 0
    assert application.symmetric_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_storage_submit_replays_and_exports_bytes() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("layout"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    assert _value(committed, "weight_count") == 10
    assert _value(committed, "group_count") == 4
    assert _value(committed, "ideal_payload_bytes") == 4
    assert _value(committed, "short_payload_bytes") == 6
    assert _value(committed, "padded_payload_bytes") == 8
    assert _value(committed, "short_metadata_bytes") == 12
    assert _value(committed, "short_total_bytes") == 18
    assert _value(committed, "padded_total_bytes") == 20
    assert _value(committed, "short_signed_byte_savings") == 2
    assert _value(committed, "padded_signed_byte_savings") == 0
    assert _value(committed, "short_padded_code_slots") == 0
    assert _value(committed, "padded_padded_code_slots") == 2
    short_ratio = _value(committed, "short_baseline_to_estimate_ratio")
    padded_ratio = _value(committed, "padded_baseline_to_estimate_ratio")
    assert isinstance(short_ratio, float) and isinstance(padded_ratio, float)
    assert math.isfinite(short_ratio) and math.isfinite(padded_ratio)
    assert math.isclose(short_ratio, 10 / 9, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(padded_ratio, 1, rel_tol=1e-12, abs_tol=1e-12)
    assert application.grouped_storage_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("layout"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.grouped_storage_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    negative = application.coordinator.submit(
        "session-a",
        _request(
            "negative",
            rows=1,
            cols=1,
            group_width=8,
            bits=2,
            scale_bytes=2,
            zero_point_bytes=1,
            baseline_bytes_per_weight=1,
        ),
    )
    assert negative.state == "succeeded"
    assert _value(negative, "short_signed_byte_savings") == -3
    assert _value(negative, "padded_signed_byte_savings") == -4
    assert _value(negative, "padded_padded_code_slots") == 7
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "analytical_grouped_quantization_storage"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [119, 120]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [120, 122]
    text = " ".join(provenance.limitations)
    assert "C05-M02" in text and "C05-M03" in text
    assert "derived" in text
    assert "byte" in text
    assert "tail" in text
    assert "row" in text
    assert "Metadata" in text or "metadata" in text
    assert "request digest" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch05.grouped_quantization_storage_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        negative.run_id,
        "exports/session-a/grouped-quantization-storage.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == negative.result.provenance  # type: ignore[union-attr]
    assert "NaN" not in body and "Infinity" not in body
    assert "-3" in body and "-4" in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-grouped-storage.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.grouped_storage_handler.calls == 2
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
