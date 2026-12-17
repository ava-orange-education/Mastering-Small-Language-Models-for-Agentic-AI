"""Packaged catalog, coordinator, replay, and export for ticket-action review."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch15.ticket_action_review_gate"


def _request(
    action_id: str,
    role: str,
    review: str,
    ticket_id: str,
    action: str,
    priority: str,
    flag: bool,
) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "role": role,
            "review": review,
            "proposal": {
                "ticket_id": ticket_id,
                "action": action,
                "priority": priority,
                "requires_human_review": flag,
            },
        },
    )


def _decision(run: object) -> int:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}["decision"].scalar
    assert scalar is not None and scalar.state == "finite"
    assert scalar.value is not None
    return int(scalar.value)


def test_r15_ticket_discovery_and_a_bad_proposal_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter15 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_15")
    assert chapter15.experiment_ids[0] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    malformed = RunRequest(
        contract_schema_version="0.1.0",
        action_id="malformed",
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "role": "viewer",
            "review": "none",
            "proposal": {"ticket_id": "T-1", "action": "classify", "priority": "low"},
        },
    )
    control = _request("control", "viewer", "none", "T\n1", "classify", "low", False)
    blank = _request("blank", "viewer", "none", " ", "classify", "low", False)
    rejected = (
        application.coordinator.submit("session-a", malformed),
        application.coordinator.submit("session-a", control),
        application.coordinator.submit("session-a", blank),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.ticket_handler.calls == 0
    assert application.batch_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r15_ticket_replays_and_exports_the_decision() -> None:
    application = compose()
    primary = application.coordinator.submit(
        "session-a",
        _request("classify", "viewer", "none", "T-1", "classify", "low", False),
    )
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _decision(primary) == 1
    assert application.ticket_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit(
        "session-a",
        _request("classify", "viewer", "none", "T-1", "classify", "low", False),
    )
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.ticket_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    cases = (
        ("denied", "viewer", "none", "T-1", "close", "medium", False, 2),
        ("pending", "operator", "none", "T-1", "close", "medium", False, 4),
        ("approved", "operator", "approved", "T-1", "close", "medium", False, 1),
        ("high", "operator", "approved", "T-1", "close", "high", False, 4),
        ("unknown", "operator", "none", "T-2", "classify", "low", False, 3),
        ("flagged", "operator", "none", "T-1", "classify", "low", True, 4),
    )
    runs = []
    for action_id, role, review, ticket_id, action, priority, flag, code in cases:
        run = application.coordinator.submit(
            "session-a",
            _request(action_id, role, review, ticket_id, action, priority, flag),
        )
        assert run.state == "succeeded"
        assert _decision(run) == code
        runs.append(run)
    assert application.ticket_handler.calls == 7
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "ticket_action_review_gate"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(359, 359), (352, 355)]
    assert provenance.source_refs[0].section_label == "C15-A07"
    assert provenance.source_refs[0].code_ids == ("Code 15.1.py",)
    assert provenance.source_refs[1].section_label == "C15-A04"
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C15-A07" in text and "359" in text and "352" in text and "355" in text
    assert "Code 15.1.py" in text and "supplementary" in text
    assert "Decision is eligible." in text and "request digest" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch15.ticket_action_review_gate_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == "eligible"
    pending = runs[1].result
    assert pending is not None
    pending_check = [
        check
        for check in pending.checks
        if check.check_id == "ch15.ticket_action_review_gate_required_outputs"
    ]
    assert pending_check[0].status == "pass"
    assert pending_check[0].evidence_reference == "review_required"
    exported_text = _export(application, primary.run_id, "exports/session-a/ticket-action.json")
    assert "eligible" in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.ticket_handler.calls == 7
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-ticket.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.ticket_handler.calls == 7
    assert application.runtime.acquire_count == 7  # type: ignore[attr-defined]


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
