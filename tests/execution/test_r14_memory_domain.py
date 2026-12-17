"""Packaged catalog, coordinator, replay, and export for memory domains."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch14.memory_domain_capacity"


def _host(available: int = 4096, kv: int = 0, fixed: bool = False) -> dict[str, int]:
    if fixed:
        parts = (512, 256, 128, 64, 64)
    else:
        parts = (0, 0, 0, 0, 0)
    weights, activations, runtime, buffers, safety = parts
    return {
        "available_mib": available,
        "weights_mib": weights,
        "activations_mib": activations,
        "runtime_mib": runtime,
        "buffers_mib": buffers,
        "safety_mib": safety,
        "kv_per_sequence_mib": kv,
    }


def _device() -> dict[str, int]:
    return {
        "available_mib": 8192,
        "weights_mib": 2048,
        "activations_mib": 512,
        "runtime_mib": 256,
        "buffers_mib": 128,
        "safety_mib": 128,
        "kv_per_sequence_mib": 224,
    }


def _request(action_id: str, host: object, device: object, **overrides: object) -> RunRequest:
    values: dict[str, object] = {"host": host, "device": device}
    values.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def _cell(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    assert table is not None and len(table.rows) == 1
    return table.rows[0][0]


def test_r14_memory_discovery_and_a_bad_domain_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter14 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_14")
    assert chapter14.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    both_zero = _request("both-zero", _host(), _device() | {"kv_per_sequence_mib": 0})
    negative = _request("negative", _host(available=-1), _device())
    extra = _request("extra", _host(), _device(), note=1)
    rejected = (
        application.coordinator.submit("session-a", both_zero),
        application.coordinator.submit("session-a", negative),
        application.coordinator.submit("session-a", extra),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.memory_handler.calls == 0
    assert application.throughput_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r14_memory_replays_and_exports_the_device_residual() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", _host(), _device()))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "decision").value == 1
    assert _scalar(primary, "host_fixed_mib").unit == "MiB"
    assert _scalar(primary, "host_fixed_mib").value == 0
    assert _scalar(primary, "device_fixed_mib").value == 3072
    assert _scalar(primary, "device_headroom_mib").value == 5120
    assert _cell(primary, "sequence_limit").value == 22
    assert _cell(primary, "sequence_limit").unit == "count"
    assert _cell(primary, "device_sequence_limit").value == 22
    assert _cell(primary, "host_sequence_limit").state == "unavailable"
    assert _cell(primary, "host_sequence_limit").reason_code == "no_sequence_limit"
    assert _cell(primary, "device_residual_mib").value == 192
    assert _cell(primary, "device_residual_mib").unit == "MiB"
    assert _scalar(primary, "limiter_count").value == 1
    assert application.memory_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", _host(), _device()))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.memory_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    shared = application.coordinator.submit(
        "session-a",
        _request("shared", _host(2048, kv=128, fixed=True), _device()),
    )
    blocked = application.coordinator.submit(
        "session-a",
        _request("blocked", _host(1023, kv=128, fixed=True), _device()),
    )
    assert shared.state == "succeeded" and blocked.state == "succeeded"
    assert _cell(shared, "sequence_limit").value == 8
    assert _scalar(shared, "host_headroom_mib").value == 1024
    assert _cell(shared, "host_residual_mib").value == 0
    assert _cell(shared, "device_residual_mib").value == 3328
    assert _scalar(blocked, "decision").value == 2
    assert _cell(blocked, "sequence_limit").state == "unavailable"
    assert _cell(blocked, "sequence_limit").reason_code == "base_infeasible"
    assert _scalar(blocked, "host_headroom_mib").value == -1
    assert _scalar(blocked, "device_headroom_mib").value == 5120
    assert _cell(blocked, "device_residual_mib").state == "unavailable"
    assert application.memory_handler.calls == 3
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "memory_domain_capacity"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(338, 338)]
    assert provenance.source_refs[0].section_label == "C14-M04"
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C14-M04" in text and "338" in text
    assert "integer MiB" in text and "supplementary" in text
    assert "The shared sequence limit is 22." in text
    assert "request digest" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch14.memory_domain_capacity_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == (
        "base_feasible|22|device|0,4096,no_sequence_limit|3072,5120,22|4096,192"
    )
    blocked_check = [
        check
        for check in blocked.result.checks
        if check.check_id == "ch14.memory_domain_capacity_required_outputs"
    ]
    assert blocked_check[0].status == "pass"
    assert blocked_check[0].evidence_reference is not None
    assert blocked_check[0].evidence_reference.startswith("base_infeasible|base_infeasible|host|")
    exported_text = _export(application, primary.run_id, "exports/session-a/memory-domain.json")
    assert "base_feasible|22|device|" in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.memory_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-memory.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.memory_handler.calls == 3
    assert application.runtime.acquire_count == 3  # type: ignore[attr-defined]


def _export(application: object, run_id: str, key: str) -> str:
    artifact = application.coordinator.export_run("session-a", run_id, key)  # type: ignore[attr-defined]
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(text))
    assert exported.provenance is not None
    assert _finite(text)
    return text


def _finite(text: str) -> bool:
    def walk(value: object) -> bool:
        if isinstance(value, float):
            return math.isfinite(value)
        if isinstance(value, dict):
            return all(walk(item) for item in value.values())
        if isinstance(value, list):
            return all(walk(item) for item in value)
        return True

    return walk(json.loads(text))
