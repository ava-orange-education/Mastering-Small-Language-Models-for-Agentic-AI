"""Packaged catalog, coordinator, and export for the UTF-8 byte diagnostic."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch04.utf8_byte_tokenizer_diagnostic"
_TERMS = ["abc", "é", "e\u0301", "🙂", ""]


def _request(action_id: str, terms: list[str]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"terms": terms},
    )


def test_r05_utf8_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    utf8 = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert utf8.experiment_version == "0.1.0"
    chapter4 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_04")
    assert _EXPERIMENT in chapter4.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("surrogate", ["\ud800"]))
    over_limit = application.coordinator.submit("session-a", _request("long", ["a"] * 7))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.utf8_handler.calls == 0
    assert application.induction_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_utf8_submit_replays_and_exports_text_and_absence() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("terms", _TERMS))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    byte_ids = outputs["byte_ids"].table
    measurements = outputs["term_measurements"].table
    weighted = outputs["weighted_ratio"].table
    assert byte_ids is not None and measurements is not None and weighted is not None
    assert [row[2].value for row in byte_ids.rows] == [
        97, 98, 99, 195, 169, 101, 204, 129, 240, 159, 153, 130,
    ]
    assert [row[1].value for row in measurements.rows] == [3, 1, 2, 1, 0]
    assert [row[2].value for row in measurements.rows] == [3, 2, 3, 4, 0]
    assert [row[4].value for row in measurements.rows] == [1, 1, 1, 1, 1]
    assert weighted.rows[0][0].state == "finite"
    assert outputs["warning"].scalar is not None and outputs["warning"].scalar.value == 1
    assert application.utf8_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("terms", _TERMS))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.utf8_handler.calls == 1
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_utf8_byte_tokenizer"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [88, 89]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [90, 90]
    assert provenance.source_refs[1].code_ids == ("Code 4.1.py",)
    text = " ".join(provenance.limitations)
    assert "strict UTF-8" in text
    assert "max(1, Unicode code point count)" in text
    assert "not grapheme clusters" in text
    assert "unweighted_mean > 0.50" in text
    assert "supplementary" in text
    assert "request digest" in text
    assert "Term count is 5." in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch04.utf8_byte_tokenizer_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/utf8-byte-tokenizer.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.normalized_parameters["terms"] == _TERMS
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body
    assert application.utf8_handler.calls == 1

    absent = application.coordinator.submit("session-a", _request("empty", []))
    assert absent.state == "succeeded" and absent.result is not None
    absent_outputs = {item.output_id: item for item in absent.result.outputs}
    absent_bytes = absent_outputs["byte_ids"].table
    absent_weighted = absent_outputs["weighted_ratio"].table
    assert absent_bytes is not None and absent_bytes.rows == ()
    assert absent_weighted is not None
    assert absent_weighted.rows[0][0].value is None
    assert absent_weighted.rows[0][0].reason_code == "zero_code_point_denominator"
    assert absent_outputs["warning"].scalar is not None
    assert absent_outputs["warning"].scalar.value == 0
    absent_artifact = application.coordinator.export_run(
        "session-a",
        absent.run_id,
        "exports/session-a/utf8-byte-tokenizer-empty.json",
    )
    absent_body = application.storage.read(absent_artifact.storage_key)
    assert absent_body is not None
    absent_text = absent_body.decode("utf-8")
    absent_export = ExportEnvelope.model_validate(json.loads(absent_text))
    assert absent_export.normalized_parameters["terms"] == []
    assert "zero_code_point_denominator" in absent_text
    assert '"value":null' in absent_text or '"value": null' in absent_text
    assert "NaN" not in absent_text and "Infinity" not in absent_text
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            absent.run_id,
            "exports/stolen-utf8-byte-tokenizer.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.utf8_handler.calls == 2
