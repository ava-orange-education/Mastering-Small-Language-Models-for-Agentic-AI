"""Packaged catalog, coordinator, replay, and export for release acceptance."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch13.release_acceptance_gate"
_EQUAL = (9000, 120, 512, 9900, 200)
_EVIDENCE = "quality=pass,latency=pass,memory=pass,reliability=pass,cost=pass,policy=pass|"


def _request(
    action_id: str,
    measured: tuple[object, ...] = _EQUAL,
    policy: object = True,
    **overrides: object,
) -> RunRequest:
    measured_keys = (
        "quality_bps",
        "latency_ms",
        "memory_mib",
        "reliability_bps",
        "cost_micro",
    )
    limit_keys = (
        "minimum_quality_bps",
        "maximum_latency_ms",
        "maximum_memory_mib",
        "minimum_reliability_bps",
        "maximum_cost_micro",
    )
    values: dict[str, object] = {}
    values.update(zip(measured_keys, measured, strict=True))
    values.update(zip(limit_keys, _EQUAL, strict=True))
    values["policy_passed"] = policy
    values.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def _value(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar.value


def test_r13_acceptance_discovery_and_a_bad_candidate_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter13 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_13")
    assert chapter13.experiment_ids[4] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    extra = application.coordinator.submit("session-a", _request("extra", note=1))
    negative = application.coordinator.submit("session-a", _request("negative", measured=(-1, 120, 512, 9900, 200)))
    flagged = application.coordinator.submit("session-a", _request("flag", policy=1))
    rejected = (extra, negative, flagged)
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.acceptance_handler.calls == 0
    assert application.review_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r13_acceptance_replays_and_exports_ordered_gates() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _value(primary, "decision") == 1
    assert _value(primary, "failed_count") == 0
    for name in ("quality", "latency", "memory", "reliability", "cost", "policy"):
        assert _value(primary, name) == 1
    assert application.acceptance_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.acceptance_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    latency = application.coordinator.submit(
        "session-a",
        _request("latency", measured=(9500, 128, 512, 9900, 200)),
    )
    cost = application.coordinator.submit(
        "session-a",
        _request("cost", measured=(9000, 120, 512, 9900, 201)),
    )
    policy = application.coordinator.submit("session-a", _request("policy", policy=False))
    assert latency.state == "succeeded"
    assert cost.state == "succeeded"
    assert policy.state == "succeeded"
    assert _value(latency, "decision") == 2
    assert _value(latency, "latency") == 2
    assert _value(latency, "failed_count") == 1
    assert _value(cost, "cost") == 2
    assert _value(policy, "policy") == 2
    assert application.acceptance_handler.calls == 4
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "release_acceptance_gate"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(306, 306), (306, 306), (306, 306), (321, 321)]
    assert provenance.source_refs[0].section_label == "C13-M02"
    assert provenance.source_refs[1].section_label == "Figure 13.2"
    assert provenance.source_refs[2].section_label == "PC-306"
    assert provenance.source_refs[3].section_label == "Chapter 13 exercise"
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C13-M02" in text and "Figure 13.2" in text and "PC-306" in text
    assert "321" in text and "supplementary" in text
    assert "request digest" in text
    assert "eligible_for_review" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch13.release_acceptance_gate_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == _EVIDENCE
    latency_checks = [
        check
        for check in latency.result.checks
        if check.check_id == "ch13.release_acceptance_gate_required_outputs"
    ]
    assert latency_checks[0].status == "pass"
    assert latency_checks[0].evidence_reference is not None
    assert latency_checks[0].evidence_reference.endswith("|latency")
    exported_text = _export(application, primary.run_id, "exports/session-a/release-acceptance.json")
    assert _EVIDENCE in exported_text
    assert "eligible_for_review" in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.acceptance_handler.calls == 4
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-acceptance.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.acceptance_handler.calls == 4
    assert application.runtime.acquire_count == 4  # type: ignore[attr-defined]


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
