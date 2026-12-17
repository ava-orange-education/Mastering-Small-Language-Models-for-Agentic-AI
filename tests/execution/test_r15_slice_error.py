"""Packaged catalog, coordinator, replay, and export for slice error rates."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch15.slice_error_rate_comparison"
_PAIR = (
    {"slice_id": "A", "sample_count": 100, "error_count": 2},
    {"slice_id": "B", "sample_count": 10, "error_count": 3},
)
_EVIDENCE = "5/110|0.045454545454545456|0.28|A>B|A:2/100:0.02,B:3/10:0.3"


def _request(action_id: str, slices: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"slices": slices},
    )


def _cell(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    assert table is not None
    return table.rows[0][0]


def test_r15_slice_discovery_and_a_bad_row_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter15 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_15")
    assert chapter15.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = (
        application.coordinator.submit("session-a", _request("empty", ())),
        application.coordinator.submit("session-a", _request("duplicate", (_PAIR[0], _PAIR[0]))),
        application.coordinator.submit(
            "session-a",
            _request("over", ({"slice_id": "A", "sample_count": 10, "error_count": 11},)),
        ),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.slice_handler.calls == 0
    assert application.violation_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r15_slice_replays_and_exports_finite_zero_and_unavailable() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", _PAIR))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    rates = {item.output_id: item for item in primary.result.outputs}["slice_rates"].table
    assert rates is not None
    assert [row[2].value for row in rates.rows] == [0.02, 0.3]
    assert _cell(primary, "pooled_rate").value == 5 / 110
    assert _cell(primary, "rate_spread").value == 0.28
    assert application.slice_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", _PAIR))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.slice_handler.calls == 1
    quiet = application.coordinator.submit(
        "session-a",
        _request("quiet", ({"slice_id": "A", "sample_count": 10, "error_count": 0},)),
    )
    blank = application.coordinator.submit(
        "session-a",
        _request(
            "blank",
            (
                {"slice_id": "A", "sample_count": 0, "error_count": 0},
                {"slice_id": "B", "sample_count": 0, "error_count": 0},
            ),
        ),
    )
    assert quiet.state == "succeeded" and blank.state == "succeeded"
    quiet_rates = {item.output_id: item for item in quiet.result.outputs}["slice_rates"].table
    assert quiet_rates is not None
    assert quiet_rates.rows[0][2].state == "finite"
    assert quiet_rates.rows[0][2].value == 0.0
    assert _cell(quiet, "rate_spread").state == "unavailable"
    assert _cell(quiet, "rate_spread").reason_code == "insufficient_nonempty_slices"
    blank_rates = {item.output_id: item for item in blank.result.outputs}["slice_rates"].table
    assert blank_rates is not None
    assert blank_rates.rows[0][2].state == "unavailable"
    assert blank_rates.rows[0][2].reason_code == "zero_sample_count"
    assert _cell(blank, "pooled_rate").reason_code == "zero_total_sample_count"
    assert application.slice_handler.calls == 3
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "slice_error_rate_comparison"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(361, 362), (361, 362), (361, 362)]
    labels = [ref.section_label for ref in provenance.source_refs]
    assert labels == ["C15-A08", "C15-A09", "Chapter 15 section 5"]
    text = " ".join(provenance.limitations)
    assert "361" in text and "362" in text and "supplementary" in text
    assert "Pooled counts are 5/110." in text and "Rate spread is 0.28." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch15.slice_error_rate_comparison_required_outputs"
    ]
    assert passed[0].status == "pass" and passed[0].evidence_reference == _EVIDENCE
    quiet_export = _export(application, quiet.run_id, "exports/session-a/slice-quiet.json")
    blank_export = _export(application, blank.run_id, "exports/session-a/slice-blank.json")
    assert "insufficient_nonempty_slices" in quiet_export
    assert "zero_sample_count" not in quiet_export
    assert '"state":"unavailable"' in blank_export
    assert "zero_sample_count" in blank_export
    assert "zero_total_sample_count" in blank_export
    assert application.slice_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-slices.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.slice_handler.calls == 3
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
