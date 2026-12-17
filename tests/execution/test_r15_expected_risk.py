"""Packaged catalog, coordinator, replay, and export for additive risk."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch15.expected_additive_risk"
_PAIR = (
    {"mode_id": "a", "probability_bps": 1000, "impact_units": 10},
    {"mode_id": "b", "probability_bps": 2000, "impact_units": 5},
)
_EVIDENCE = "20000|2.0|a:1.0,b:1.0"


def _request(action_id: str, modes: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"modes": modes},
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r15_risk_discovery_and_a_bad_row_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter15 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_15")
    assert chapter15.experiment_ids[1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    empty = _request("empty", ())
    duplicate = _request("duplicate", (_PAIR[0], _PAIR[0]))
    over = _request(
        "over",
        ({"mode_id": "a", "probability_bps": 1, "impact_units": 100_001},),
    )
    rejected = (
        application.coordinator.submit("session-a", empty),
        application.coordinator.submit("session-a", duplicate),
        application.coordinator.submit("session-a", over),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.risk_handler.calls == 0
    assert application.ticket_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r15_risk_replays_and_exports_the_reference_total() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", _PAIR))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "numerator").value == 20000
    assert _scalar(primary, "expected_loss").value == 2.0
    table = {item.output_id: item for item in primary.result.outputs}["contributions"].table
    assert table is not None
    assert [row[0].value for row in table.rows] == [1.0, 1.0]
    assert application.risk_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", _PAIR))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.risk_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    dependent = application.coordinator.submit(
        "session-a",
        _request(
            "dependent",
            (
                {"mode_id": "a", "probability_bps": 8000, "impact_units": 10},
                {"mode_id": "b", "probability_bps": 7000, "impact_units": 5},
            ),
        ),
    )
    assert dependent.state == "succeeded"
    assert _scalar(dependent, "numerator").value == 115000
    assert _scalar(dependent, "expected_loss").value == 11.5
    zero = application.coordinator.submit(
        "session-a",
        _request("zero", ({"mode_id": "a", "probability_bps": 0, "impact_units": 5},)),
    )
    certain = application.coordinator.submit(
        "session-a",
        _request("certain", ({"mode_id": "a", "probability_bps": 10000, "impact_units": 4},)),
    )
    assert zero.state == "succeeded" and certain.state == "succeeded"
    assert _scalar(zero, "expected_loss").value == 0.0
    assert _scalar(certain, "numerator").value == 40000
    assert _scalar(certain, "expected_loss").value == 4.0
    assert application.risk_handler.calls == 4
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "expected_additive_risk"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(352, 352)]
    assert provenance.source_refs[0].section_label == "C15-M01"
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C15-M01" in text and "352" in text and "supplementary" in text
    assert "co-occur" in text
    assert "Numerator is 20000." in text and "Expected loss is 2.0." in text
    assert "request digest" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch15.expected_additive_risk_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == _EVIDENCE
    exported_text = _export(application, primary.run_id, "exports/session-a/additive-risk.json")
    assert _EVIDENCE in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.risk_handler.calls == 4
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-risk.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.risk_handler.calls == 4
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
