"""Packaged catalog, coordinator, replay, and export for arithmetic verification."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch04.synthetic_arithmetic_verification"
_ROWS = [
    [2, 3, 5],
    [2, 3, 5],
    [2, 3, 6],
    [3, 2, 7],
    [4, 2, 999],
    [4, 2, 10],
]


def _request(action_id: str, *, rows: list[list[int]] | None = None) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"rows": _ROWS if rows is None else rows},
    )


def test_r05_arithmetic_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert discovered[-1].experiment_version == "0.1.0"
    chapter4 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_04")
    assert _EXPERIMENT in chapter4.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("zero", rows=[[0, 1, 1]]))
    over_limit = application.coordinator.submit("session-a", _request("long", rows=[[1, 1, 2]] * 9))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.arithmetic_handler.calls == 0
    assert application.mixture_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_arithmetic_submit_replays_and_exports_rate_and_absence() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("rows"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    ledger = outputs["ledger"].table
    assert ledger is not None and len(ledger.rows) == 6
    assert [row[0].value for row in ledger.rows] == [0, 1, 2, 3, 4, 5]
    assert [row[4].value for row in ledger.rows] == [5, 5, 5, 7, 10, 10]
    assert [row[5].value for row in ledger.rows] == [1, 2, 3, 1, 3, 1]
    assert outputs["attempted"].scalar is not None and outputs["attempted"].scalar.value == 6
    assert outputs["accepted"].scalar is not None and outputs["accepted"].scalar.value == 3
    assert outputs["incorrect"].scalar is not None and outputs["incorrect"].scalar.value == 2
    assert outputs["duplicate"].scalar is not None and outputs["duplicate"].scalar.value == 1
    rate = outputs["acceptance_rate"].table
    assert rate is not None and rate.rows[0][0].state == "finite" and rate.rows[0][0].value == 0.5
    assert application.arithmetic_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("rows"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.arithmetic_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_synthetic_arithmetic_verification"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [99, 99, 99]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [101, 101, 101]
    assert provenance.source_refs[1].code_ids == ("Code 4.5.py",)
    text = " ".join(provenance.limitations)
    assert "a*b + (a-b)" in text
    assert "incorrect_answer precedes duplicate" in text
    assert "ordered-seed" in text
    assert "supplementary" in text
    assert "Figure 4.4" in text
    assert "request digest" in text
    assert "Row count is 6." in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch04.synthetic_arithmetic_verification_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/synthetic-arithmetic.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.normalized_parameters["rows"] == _ROWS
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body
    assert application.arithmetic_handler.calls == 1

    absent = application.coordinator.submit("session-a", _request("empty", rows=[]))
    assert absent.state == "succeeded" and absent.result is not None
    absent_outputs = {item.output_id: item for item in absent.result.outputs}
    absent_ledger = absent_outputs["ledger"].table
    absent_rate = absent_outputs["acceptance_rate"].table
    assert absent_ledger is not None and absent_ledger.rows == ()
    assert absent_rate is not None
    assert absent_rate.rows[0][0].value is None
    assert absent_rate.rows[0][0].reason_code == "zero_attempted_count"
    absent_artifact = application.coordinator.export_run(
        "session-a",
        absent.run_id,
        "exports/session-a/synthetic-arithmetic-empty.json",
    )
    absent_body = application.storage.read(absent_artifact.storage_key)
    assert absent_body is not None
    absent_text = absent_body.decode("utf-8")
    absent_export = ExportEnvelope.model_validate(json.loads(absent_text))
    assert absent_export.normalized_parameters["rows"] == []
    assert absent_export.provenance == absent.result.provenance
    assert "zero_attempted_count" in absent_text
    assert '"value":null' in absent_text or '"value": null' in absent_text
    assert "NaN" not in absent_text and "Infinity" not in absent_text
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            absent.run_id,
            "exports/stolen-synthetic-arithmetic.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.arithmetic_handler.calls == 2
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
