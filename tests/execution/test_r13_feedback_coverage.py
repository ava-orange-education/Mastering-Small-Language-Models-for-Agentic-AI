"""Packaged catalog, coordinator, replay, and export for feedback coverage."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch13.feedback_coverage_drift"


def _request(action_id: str, baseline: object, current: object, **overrides: object) -> RunRequest:
    values: dict[str, object] = {"baseline": baseline, "current": current}
    values.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def _window(corrections: int, known: int, pending: int) -> dict[str, int]:
    return {
        "corrections": corrections,
        "known_noncorrections": known,
        "pending": pending,
    }


def _count(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar.value


def _cell(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    assert table is not None and len(table.rows) == 1
    return table.rows[0][0]


def test_r13_feedback_discovery_and_a_bad_window_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter13 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_13")
    assert chapter13.experiment_ids[6] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    negative = _request("negative", _window(-1, 0, 0), _window(1, 1, 0))
    extra = _request("extra", _window(1, 1, 0), _window(1, 1, 0), note=1)
    over = _request("over", _window(10_001, 0, 0), _window(1, 1, 0))
    rejected = (
        application.coordinator.submit("session-a", negative),
        application.coordinator.submit("session-a", extra),
        application.coordinator.submit("session-a", over),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.feedback_handler.calls == 0
    assert application.canary_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r13_feedback_replays_and_exports_the_exact_fraction() -> None:
    application = compose()
    primary = application.coordinator.submit(
        "session-a",
        _request("primary", _window(2, 6, 2), _window(4, 4, 2)),
    )
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _count(primary, "baseline_observed") == 8
    assert _count(primary, "baseline_total") == 10
    assert _count(primary, "current_observed") == 8
    assert _count(primary, "current_total") == 10
    assert _cell(primary, "baseline_correction_rate").value == 0.25
    assert _cell(primary, "current_correction_rate").value == 0.5
    assert _cell(primary, "baseline_coverage").value == 0.8
    assert _cell(primary, "current_coverage").value == 0.8
    assert _cell(primary, "tv_numerator").value == 16
    assert _cell(primary, "tv_denominator").value == 64
    assert _cell(primary, "total_variation").value == 16 / 64
    assert application.feedback_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit(
        "session-a",
        _request("primary", _window(2, 6, 2), _window(4, 4, 2)),
    )
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.feedback_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    widened = application.coordinator.submit(
        "session-a",
        _request("widened", _window(2, 6, 2), _window(4, 4, 8)),
    )
    pending = application.coordinator.submit(
        "session-a",
        _request("pending", _window(2, 6, 2), _window(0, 0, 4)),
    )
    empty = application.coordinator.submit(
        "session-a",
        _request("empty", _window(0, 0, 0), _window(4, 4, 2)),
    )
    assert widened.state == "succeeded"
    assert pending.state == "succeeded"
    assert empty.state == "succeeded"
    assert _count(widened, "current_total") == 16
    assert _cell(widened, "current_coverage").value == 0.5
    assert _cell(widened, "total_variation").value == 0.25
    assert _cell(pending, "current_coverage").value == 0.0
    assert _cell(pending, "current_correction_rate").state == "unavailable"
    assert _cell(pending, "current_correction_rate").reason_code == "zero_observed_count"
    assert _cell(pending, "total_variation").state == "unavailable"
    assert _cell(empty, "baseline_coverage").state == "unavailable"
    assert _cell(empty, "baseline_coverage").reason_code == "zero_total_count"
    assert _cell(empty, "baseline_correction_rate").reason_code == "zero_observed_count"
    assert _cell(empty, "total_variation").reason_code == "zero_observed_count"
    assert application.feedback_handler.calls == 4
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "feedback_coverage_drift"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(320, 320), (320, 320), (320, 320)]
    assert provenance.source_refs[0].section_label == "C13-A12"
    assert provenance.source_refs[1].section_label == "Code 13.3.py"
    assert provenance.source_refs[1].code_ids == ("Code 13.3.py",)
    assert provenance.source_refs[2].section_label == "C13-A13"
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C13-A12" in text and "Code 13.3.py" in text and "320" in text
    assert "C13-A13" in text and "supplementary" in text
    assert "16 over 64" in text and "request digest" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch13.feedback_coverage_drift_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == "0.25|0.5|0.8|0.8|16/64"
    pending_check = [
        check
        for check in pending.result.checks
        if check.check_id == "ch13.feedback_coverage_drift_required_outputs"
    ]
    assert pending_check[0].status == "pass"
    assert pending_check[0].evidence_reference is not None
    assert pending_check[0].evidence_reference.endswith("|zero_observed_count")
    exported_text = _export(application, primary.run_id, "exports/session-a/feedback-coverage.json")
    assert "16/64" in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.feedback_handler.calls == 4
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-feedback.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.feedback_handler.calls == 4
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
