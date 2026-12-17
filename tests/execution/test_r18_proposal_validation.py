"""Packaged catalog, coordinator, replay, and export for proposal validation."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch18.bounded_proposal_validation"
_EVIDENCE = (
    "accepted|12|3|3|2||10,16,4,4|"
    "17:1:fail:out_of_range,not_divisible;11:2:fail:not_divisible;12:3:pass:"
)


def _request(action_id: str, attempts: int = 4, tail: object = 16) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "proposals": [17, 11, 12, tail],
            "min_value": 10,
            "max_value": 16,
            "divisor": 4,
            "max_attempts": attempts,
        },
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def _cell(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    return {item.output_id: item for item in result.outputs}[output_id].table.rows[0][0]


def test_r18_proposal_discovery_and_a_bad_tail_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter18 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_18")
    assert chapter18.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("unused", 1, 10001))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.validation_handler.calls == 0
    assert application.routing_handler.calls == 0
    assert application.joule_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r18_proposal_validation_replays_and_exports_the_acceptance() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "status").value == 1
    assert _scalar(primary, "stop_code").value == 0
    assert _scalar(primary, "attempt_count").value == 3
    assert _scalar(primary, "rejection_count").value == 2
    assert _cell(primary, "selected_value").value == 12
    assert _cell(primary, "attempt_index").value == 3
    trace = {item.output_id: item for item in primary.result.outputs}["trace"].table
    assert trace.total_count == 3
    assert [row[0].value for row in trace.rows] == [17, 11, 12]
    assert [row[3].value for row in trace.rows] == [1, 0, 0]
    assert [row[4].value for row in trace.rows] == [1, 1, 0]
    assert application.validation_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.validation_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "bounded_proposal_validation"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(425, 427), (427, 427)]
    assert [ref.section_label for ref in provenance.source_refs] == ["C18-M05", "C18-A03"]
    assert provenance.source_refs[1].code_ids == ("Code 18.2.py",)
    text = " ".join(provenance.limitations)
    assert "C18-M05" in text and "Figure 18.3" in text and "425" in text and "427" in text
    assert "Code 18.2.py" in text and "supplementary" in text
    assert "Status is accepted." in text
    assert "Selection is 12." in text
    assert "Rejection count is 2." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch18.bounded_proposal_validation_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/proposal-validation.json")
    assert "12" in exported
    assert application.validation_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-proposal.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.validation_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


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
