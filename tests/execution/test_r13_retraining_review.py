"""Packaged catalog, coordinator, replay, and export for retraining review."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch13.retraining_review_trigger"
_KEYS = (
    "data_drift",
    "performance_degradation",
    "policy_urgency",
    "business_impact",
)


def _request(
    action_id: str,
    signals: tuple[int, ...] = (2000, 5000, 9000, 4000),
    weights: tuple[int, ...] = (2500, 2500, 2500, 2500),
    threshold: int = 6000,
    policy: bool = False,
    **overrides: object,
) -> RunRequest:
    values: dict[str, object] = {
        "signals_bps": dict(zip(_KEYS, signals, strict=True)),
        "weights_bps": dict(zip(_KEYS, weights, strict=True)),
        "threshold_bps": threshold,
        "mandatory_policy_review": policy,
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


def _value(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar.value


def test_r13_review_discovery_and_a_bad_weight_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter13 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_13")
    assert chapter13.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    skewed = application.coordinator.submit(
        "session-a",
        _request("skewed", weights=(2500, 2500, 2500, 2501)),
    )
    extra = application.coordinator.submit("session-a", _request("extra", note=1))
    flagged = application.coordinator.submit("session-a", _request("flag", policy=1))  # type: ignore[arg-type]
    assert skewed.state == "rejected" and extra.state == "rejected" and flagged.state == "rejected"
    assert skewed.result is None and extra.result is None and flagged.result is None
    assert application.review_handler.calls == 0
    assert application.snapshot_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r13_review_replays_and_exports_the_exact_numerator() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _value(primary, "numerator") == 50_000_000
    assert _value(primary, "urgency") == 0.5
    assert _value(primary, "threshold_met") == 0
    assert _value(primary, "decision") == 3
    assert application.review_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.review_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    required = application.coordinator.submit("session-a", _request("policy", policy=True))
    close = application.coordinator.submit(
        "session-a",
        _request("close", signals=(6000, 5999, 0, 0), weights=(9999, 1, 0, 0)),
    )
    assert required.state == "succeeded" and close.state == "succeeded"
    assert _value(required, "decision") == 1
    assert _value(required, "threshold_met") == 0
    assert _value(required, "numerator") == 50_000_000
    assert _value(close, "numerator") == 59_999_999
    assert _value(close, "urgency") == 59_999_999 / 100_000_000
    assert _value(close, "decision") == 3
    assert application.review_handler.calls == 3
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "retraining_review_trigger"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(313, 313), (313, 313)]
    assert provenance.source_refs[0].section_label == "C13-M04"
    assert provenance.source_refs[1].section_label == "Chapter 13 section 4"
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C13-M04" in text and "313" in text and "supplementary" in text
    assert "request digest" in text
    assert "Numerator is 50000000." in text
    assert "below_threshold" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch13.retraining_review_trigger_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == "below_threshold"
    required_checks = [
        check
        for check in required.result.checks
        if check.check_id == "ch13.retraining_review_trigger_required_outputs"
    ]
    assert required_checks[0].evidence_reference == "policy_required"
    exported_text = _export(application, primary.run_id, "exports/session-a/retraining-review.json")
    assert "50000000" in exported_text
    assert "below_threshold" in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.review_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-review.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.review_handler.calls == 3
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
