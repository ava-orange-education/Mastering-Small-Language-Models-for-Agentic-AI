"""Packaged catalog, coordinator, replay, and export for context authority."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch15.context_authority_gate"
_FIXTURE = (
    {"entry_id": "e1", "origin": "control_plane", "role": "instruction", "relevant": False},
    {"entry_id": "e2", "origin": "retrieved_document", "role": "instruction", "relevant": True},
    {"entry_id": "e3", "origin": "retrieved_document", "role": "evidence", "relevant": True},
    {"entry_id": "e4", "origin": "tool_result", "role": "evidence", "relevant": False},
    {"entry_id": "e5", "origin": "control_plane", "role": "evidence", "relevant": True},
)
_EVIDENCE = (
    "control_instruction,instruction_ineligible,evidence_only,"
    "evidence_excluded,evidence_only|1,1,2,1"
)


def _request(action_id: str, entries: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"entries": entries},
    )


def _count(run: object, output_id: str) -> int:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite" and scalar.value is not None
    return int(scalar.value)


def test_r15_authority_discovery_and_a_bad_row_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter15 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_15")
    assert chapter15.experiment_ids[4] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = (
        application.coordinator.submit("session-a", _request("empty", ())),
        application.coordinator.submit("session-a", _request("duplicate", (_FIXTURE[0], _FIXTURE[0]))),
        application.coordinator.submit(
            "session-a",
            _request(
                "bad-id",
                ({"entry_id": "e.1", "origin": "control_plane", "role": "instruction", "relevant": False},),
            ),
        ),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.authority_handler.calls == 0
    assert application.slice_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r15_authority_replays_and_exports_the_fixture_counts() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", _FIXTURE))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    decisions = {item.output_id: item for item in primary.result.outputs}["decisions"].table
    assert decisions is not None
    assert [row[0].value for row in decisions.rows] == [1, 2, 3, 4, 3]
    assert _count(primary, "control_instruction_count") == 1
    assert _count(primary, "instruction_ineligible_count") == 1
    assert _count(primary, "evidence_only_count") == 2
    assert _count(primary, "evidence_excluded_count") == 1
    assert application.authority_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", _FIXTURE))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.authority_handler.calls == 1
    tool = application.coordinator.submit(
        "session-a",
        _request(
            "tool",
            ({"entry_id": "t", "origin": "tool_result", "role": "instruction", "relevant": True},),
        ),
    )
    assert tool.state == "succeeded"
    assert _count(tool, "instruction_ineligible_count") == 1
    assert _count(tool, "control_instruction_count") == 0
    assert application.authority_handler.calls == 2
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "context_authority_gate"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(352, 355), (352, 355), (352, 355), (354, 354)]
    labels = [ref.section_label for ref in provenance.source_refs]
    assert labels == ["C15-A03", "C15-A04", "Chapter 15 section 2", "Figure 15.2"]
    text = " ".join(provenance.limitations)
    assert "352" in text and "355" in text and "354" in text and "supplementary" in text
    assert "Decision counts are 1,1,2,1." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch15.context_authority_gate_required_outputs"
    ]
    assert passed[0].status == "pass" and passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/context-authority.json")
    assert _EVIDENCE in exported
    assert application.authority_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-authority.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.authority_handler.calls == 2
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]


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
