"""Packaged catalog, coordinator, replay, and export for gateway admission."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch12.gateway_route_admission"
_BANNED = ("a-fast", "a-green", "a-v2", "b-low")


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "caller_scope": " tenant-a ",
        "correlation_id": "corr-1",
        "tenant_id": "tenant-a",
        "route_name": "summarize",
        "model_version": "v1",
        "input_text": " hello ",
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


def test_r12_gateway_discovery_and_a_bad_envelope_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter12 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_12")
    assert chapter12.experiment_ids[4] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("blank", input_text="   "))
    extra = application.coordinator.submit("session-a", _request("extra", extra=1))
    assert rejected.state == "rejected" and extra.state == "rejected"
    assert rejected.result is None and extra.result is None
    assert application.gateway_handler.calls == 0
    assert application.breaker_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r12_gateway_accepts_a_period_in_the_correlation_id() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("period", correlation_id="req.1"))
    assert primary.state == "succeeded"
    assert primary.resolved_request is not None
    assert primary.resolved_request.parameters["correlation_id"] == "req.1"
    assert _value(primary, "decision") == 1
    assert _value(primary, "eligible_count") == 2
    assert _value(primary, "selected_endpoint") == 1
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch12.gateway_route_admission_required_outputs"
    ]
    assert passed[0].evidence_reference == "a-blue"
    assert application.gateway_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    fresh = compose()
    rejected = fresh.coordinator.submit("session-a", _request("slash", correlation_id="req/1"))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert fresh.gateway_handler.calls == 0
    assert fresh.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r12_gateway_replays_and_exports_the_selected_endpoint() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _value(primary, "decision") == 1
    assert _value(primary, "eligible_count") == 2
    assert _value(primary, "selected_endpoint") == 1
    assert application.gateway_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.gateway_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "gateway_route_admission"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(286, 288), (286, 288), (296, 296)]
    assert provenance.source_refs[0].section_label == "C12-A04"
    assert provenance.source_refs[1].section_label == "Chapter 12 section 3"
    assert provenance.source_refs[2].section_label == "C12-A12"
    assert provenance.source_refs[2].code_ids == ("Code 12.2.py",)
    text = " ".join(provenance.limitations)
    assert "C12-A04" in text and "286-288" in text and "296" in text
    assert "Code 12.2.py" in text and "supplementary" in text
    assert "Caller scope is tenant-a." in text
    assert "Claimed tenant is tenant-a." in text
    assert "request digest" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch12.gateway_route_admission_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == "a-blue"
    assert passed[0].expected_summary.startswith("caller scope")
    artifact = application.coordinator.export_run(
        "session-a",
        primary.run_id,
        "exports/session-a/gateway-route.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == primary.result.provenance
    assert exported.results.outputs == primary.result.outputs
    assert "a-blue" in exported_text
    assert all(endpoint_id not in exported_text for endpoint_id in _BANNED)
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert _finite(exported_text)
    assert application.gateway_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-gateway.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.gateway_handler.calls == 1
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
