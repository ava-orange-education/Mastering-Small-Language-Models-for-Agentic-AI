"""Packaged catalog, coordinator, replay, and export for worker capacity."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch12.worker_capacity_sizing"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "arrival_rate": 28,
        "service_rate_per_worker": 8,
        "worker_count": 4,
        "target_utilization_bps": 7000,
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
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar.value


def test_r12_worker_discovery_and_a_bad_count_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter12 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_12")
    assert chapter12.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("workers", worker_count=0))
    negative = application.coordinator.submit("session-a", _request("arrival", arrival_rate=-1))
    assert rejected.state == "rejected" and negative.state == "rejected"
    assert rejected.result is None and negative.result is None
    assert application.worker_handler.calls == 0
    assert application.cache_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r12_worker_replays_and_exports_finite_capacity() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _value(primary, "capacity") == 32
    assert _value(primary, "utilization") == pytest.approx(0.875, rel=1e-12, abs=1e-12)
    assert _value(primary, "stable") == 1
    assert _value(primary, "target_met") == 0
    assert _value(primary, "strict_minimum_workers") == 4
    assert _value(primary, "target_minimum_workers") == 5
    assert application.worker_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.worker_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "worker_capacity_sizing"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(291, 291), (298, 299)]
    assert provenance.source_refs[0].section_label == "C12-M03"
    assert provenance.source_refs[1].section_label == "Exercise"
    text = " ".join(provenance.limitations)
    assert "C12-M03" in text and "291" in text and "298-299" in text
    assert "supplementary" in text and "additive" in text and "basis" in text
    assert "request digest" in text
    assert "Arrival rate is 28 requests per second." in text
    assert "Worker count is 4." in text
    assert "Target utilization is 7000 basis points." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch12.worker_capacity_sizing_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("additive capacity")
    artifact = application.coordinator.export_run(
        "session-a",
        primary.run_id,
        "exports/session-a/worker-capacity.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == primary.result.provenance
    assert exported.results.outputs == primary.result.outputs
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert _finite(exported_text)
    assert application.worker_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-workers.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.worker_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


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
