"""Packaged catalog, coordinator, replay, and export for a manifest fingerprint."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch13.release_manifest_fingerprint"
_KEYS = (
    "weights",
    "tokenizer",
    "dataset_lineage",
    "configuration",
    "evaluation_report",
    "serving_specification",
)
_FINGERPRINT = "ee977adae62fbdda0c23c7caf69d9b72f14d0e05e3af6df4447f52bc9c5c90d4"


def _request(
    action_id: str,
    parameters: dict[str, object] | None = None,
    **overrides: object,
) -> RunRequest:
    values = (
        {key: str(index) * 64 for index, key in enumerate(_KEYS, start=1)}
        if parameters is None
        else dict(parameters)
    )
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


def test_r13_manifest_discovery_and_a_bad_digest_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter13 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_13")
    assert chapter13.experiment_ids[0] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    missing = {key: str(index) * 64 for index, key in enumerate(_KEYS, start=1) if key != "weights"}
    rejected = application.coordinator.submit("session-a", _request("missing", parameters=missing))
    extra = application.coordinator.submit("session-a", _request("extra", note="1" * 64))
    uppercase = application.coordinator.submit("session-a", _request("upper", weights="A" * 64))
    nonhex = application.coordinator.submit("session-a", _request("nonhex", tokenizer="g" * 64))
    short = application.coordinator.submit("session-a", _request("short", configuration="1" * 63))
    long = application.coordinator.submit("session-a", _request("long", evaluation_report="2" * 65))
    numeric = application.coordinator.submit("session-a", _request("numeric", dataset_lineage=1))
    flagged = application.coordinator.submit("session-a", _request("flag", weights=True))
    blank = application.coordinator.submit("session-a", _request("blank", tokenizer=None))
    rejected_runs = (rejected, extra, uppercase, nonhex, short, long, numeric, flagged, blank)
    assert all(run.state == "rejected" and run.result is None for run in rejected_runs)
    assert application.manifest_handler.calls == 0
    assert application.gateway_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r13_manifest_replays_and_exports_the_fingerprint() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _value(primary, "schema_version") == 1
    assert _value(primary, "byte_count") == 537
    assert application.manifest_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.manifest_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "release_manifest_fingerprint"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(305, 305)]
    assert provenance.source_refs[0].section_label == "C13-M01"
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C13-M01" in text and "305" in text and "supplementary" in text
    assert "Canonical JSON" in text
    assert "request digest" in text
    assert _FINGERPRINT in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch13.release_manifest_fingerprint_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == _FINGERPRINT
    artifact = application.coordinator.export_run(
        "session-a",
        primary.run_id,
        "exports/session-a/release-manifest.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == primary.result.provenance
    assert exported.results.outputs == primary.result.outputs
    assert _FINGERPRINT in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert _finite(exported_text)
    assert application.manifest_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-manifest.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.manifest_handler.calls == 1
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
