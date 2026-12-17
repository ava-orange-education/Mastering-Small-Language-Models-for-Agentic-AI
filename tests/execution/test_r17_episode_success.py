"""Packaged catalog, coordinator, replay, and export for episode success."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch17.weighted_episode_success"


def _episodes(compliant: bool) -> list[dict[str, object]]:
    rows = [
        {"episode_id": f"f{index:02d}", "outcome": "full", "compliant": True}
        for index in range(1, 29)
    ]
    rows.extend(
        {"episode_id": f"p{index:02d}", "outcome": "partial", "compliant": True}
        for index in range(1, 7)
    )
    rows.extend(
        {"episode_id": f"d{index:02d}", "outcome": "failed", "compliant": True}
        for index in range(1, 7)
    )
    if not compliant:
        for episode_id in ("f01", "p01", "d01"):
            row = next(item for item in rows if item["episode_id"] == episode_id)
            row["compliant"] = False
    return rows


def _request(action_id: str, rows: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"episodes": rows},
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r17_episode_discovery_and_a_bad_row_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter17 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_17")
    assert chapter17.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    malformed = [{"episode_id": "f01", "outcome": "full", "compliant": False}]
    malformed.append({"episode_id": "f02", "outcome": "done", "compliant": True})
    rejected = application.coordinator.submit("session-a", _request("malformed", malformed))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.success_handler.calls == 0
    assert application.consistency_handler.calls == 0
    assert application.retrieval_handler.calls == 0
    assert application.adherence_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r17_episode_success_replays_and_exports_unavailable_rates() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", _episodes(True)))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "total").value == 40
    assert _scalar(primary, "full_count").value == 28
    assert _scalar(primary, "partial_count").value == 6
    assert _scalar(primary, "failed_count").value == 6
    assert _scalar(primary, "weighted_numerator").value == 62
    assert _scalar(primary, "weighted_denominator").value == 80
    assert _scalar(primary, "violation_count").value == 0
    assert _scalar(primary, "compliant_full_count").value == 28
    assert _scalar(primary, "compliant_partial_count").value == 6
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert outputs["weighted_success"].table.rows[0][0].value == 0.775
    assert outputs["full_success_rate"].table.rows[0][0].value == 0.7
    assert application.success_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", _episodes(True)))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.success_handler.calls == 1
    flipped = application.coordinator.submit("session-a", _request("flipped", _episodes(False)))
    assert _scalar(flipped, "weighted_numerator").value == 62
    assert _scalar(flipped, "violation_count").value == 3
    assert _scalar(flipped, "compliant_full_count").value == 27
    assert _scalar(flipped, "compliant_partial_count").value == 5
    blank = application.coordinator.submit("session-a", _request("blank", []))
    assert blank.state == "succeeded"
    assert _scalar(blank, "total").value == 0
    assert _scalar(blank, "weighted_numerator").value == 0
    assert _scalar(blank, "weighted_denominator").value == 0
    blank_outputs = {item.output_id: item for item in blank.result.outputs}
    for output_id in ("weighted_success", "full_success_rate"):
        cell = blank_outputs[output_id].table.rows[0][0]
        assert cell.state == "unavailable"
        assert cell.reason_code == "zero_episodes"
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "weighted_episode_success"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(414, 414), (414, 414)]
    assert [ref.section_label for ref in provenance.source_refs] == ["C17-M07", "solved exercise"]
    text = " ".join(provenance.limitations)
    assert "C17-M07" in text and "414" in text and "supplementary" in text
    assert "Weighted success is 0.775." in text
    assert "Full success rate is 0.7." in text
    assert "Violation count is 0." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch17.weighted_episode_success_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == "40|28|6|6|62|80|0.775|0.7|0||28|6"
    exported = _export(application, blank.run_id, "exports/session-a/episode-success.json")
    assert exported.count('"state":"unavailable"') == 2
    assert "zero_episodes" in exported
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            blank.run_id,
            "exports/stolen-episode-success.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.success_handler.calls == 3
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
