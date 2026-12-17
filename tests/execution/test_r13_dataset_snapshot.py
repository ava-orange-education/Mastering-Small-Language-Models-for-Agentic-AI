"""Packaged catalog, coordinator, replay, and export for snapshot gates."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch13.dataset_snapshot_validation"
_BASELINE = "schema=pass,duplicates=pass,label_consistency=pass,forbidden_content=pass,distribution_shift=pass"
_SCHEMA_FAIL = "schema=fail,duplicates=not_run,label_consistency=not_run,forbidden_content=not_run,distribution_shift=not_run"
_RAW = ('"c1"', '"c2"', '"c3"', '"c4"', '"c5"', '"neutral"', '"positive"', '"policy_allowed"')
_CODES = {"pass": 1, "fail": 2, "not_run": 3}


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {"fixture": "baseline"}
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


def test_r13_snapshot_discovery_and_a_bad_selector_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter13 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_13")
    assert chapter13.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    unknown = application.coordinator.submit("session-a", _request("unknown", fixture="other"))
    blank = application.coordinator.submit("session-a", _request("blank", fixture=""))
    flagged = application.coordinator.submit("session-a", _request("flag", fixture=True))
    extra = application.coordinator.submit("session-a", _request("extra", note=1))
    rejected = (unknown, blank, flagged, extra)
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.snapshot_handler.calls == 0
    assert application.lineage_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r13_snapshot_replays_and_exports_sanitized_gates() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _value(primary, "snapshot_passed") == 1
    assert _value(primary, "record_count") == 4
    assert _value(primary, "pass_count") == 5
    assert _value(primary, "fail_count") == 0
    assert _value(primary, "not_run_count") == 0
    for name in ("schema", "duplicates", "label_consistency", "forbidden_content", "distribution_shift"):
        assert _value(primary, name) == _CODES["pass"]
    assert application.snapshot_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.snapshot_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    failed = application.coordinator.submit("session-a", _request("label", fixture="unknown_label"))
    structural = application.coordinator.submit("session-a", _request("empty", fixture="empty_snapshot"))
    assert failed.state == "succeeded" and structural.state == "succeeded"
    assert _value(failed, "snapshot_passed") == 0
    assert _value(failed, "label_consistency") == _CODES["fail"]
    assert _value(failed, "duplicates") == _CODES["pass"]
    assert _value(failed, "distribution_shift") == _CODES["pass"]
    assert _value(structural, "schema") == _CODES["fail"]
    assert _value(structural, "duplicates") == _CODES["not_run"]
    assert _value(structural, "record_count") == 0
    assert _value(structural, "not_run_count") == 4
    assert application.snapshot_handler.calls == 3
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "dataset_snapshot_validation"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(310, 310), (310, 311)]
    assert provenance.source_refs[0].section_label == "C13-M03"
    assert provenance.source_refs[1].section_label == "C13-A07"
    assert provenance.source_refs[1].code_ids == ("Code 13.2.py",)
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C13-M03" in text and "310" in text
    assert "C13-A07" in text and "Code 13.2.py" in text and "supplementary" in text
    assert "synthetic coverage proxy" in text
    assert "request digest" in text
    assert _BASELINE in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch13.dataset_snapshot_validation_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == _BASELINE
    structural_checks = [
        check
        for check in structural.result.checks
        if check.check_id == "ch13.dataset_snapshot_validation_required_outputs"
    ]
    assert structural_checks[0].status == "pass"
    assert structural_checks[0].evidence_reference == _SCHEMA_FAIL
    exported_text = _export(application, primary.run_id, "exports/session-a/dataset-snapshot.json")
    label_text = _export(application, failed.run_id, "exports/session-a/unknown-label.json")
    assert _BASELINE in exported_text
    assert all(token not in exported_text and token not in label_text for token in _RAW)
    assert application.snapshot_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-snapshot.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.snapshot_handler.calls == 3
    assert application.runtime.acquire_count == 3  # type: ignore[attr-defined]


def _export(application: object, run_id: str, key: str) -> str:
    artifact = application.coordinator.export_run("session-a", run_id, key)  # type: ignore[attr-defined]
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(text))
    assert exported.results.outputs
    assert "NaN" not in text and "Infinity" not in text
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
