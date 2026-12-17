"""Packaged catalog, coordinator, replay, and export for stage reliability."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch16.independent_stage_reliability"
_FOUR = [9800, 9500, 9700, 9600]
_NUMERATOR = "8669472000000000"
_DENOMINATOR = "10000000000000000"


def _request(action_id: str, stages: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"stages": stages},
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r16_stage_discovery_and_a_bad_path_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter16 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_16")
    assert chapter16.experiment_ids[0] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = (
        application.coordinator.submit("session-a", _request("empty", [])),
        application.coordinator.submit("session-a", _request("nine", [10000] * 9)),
        application.coordinator.submit("session-a", _request("after-zero", [0, 10001])),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.stage_handler.calls == 0
    assert application.authority_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r16_stage_replays_and_exports_the_unreduced_fraction() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", _FOUR))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "stage_count").value == 4
    assert _scalar(primary, "path_probability").value == 0.8669472
    table = {item.output_id: item for item in primary.result.outputs}["stages"].table
    assert table is not None
    assert [row[0].value for row in table.rows] == _FOUR
    assert application.stage_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", _FOUR))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.stage_handler.calls == 1
    zero = application.coordinator.submit("session-a", _request("zero", [0]))
    tiny = application.coordinator.submit("session-a", _request("tiny", [1] * 8))
    assert zero.state == "succeeded" and tiny.state == "succeeded"
    assert _scalar(zero, "path_probability").value == 0.0
    assert type(_scalar(zero, "path_probability").value) is float
    assert _scalar(tiny, "path_probability").value == 1e-32
    assert application.stage_handler.calls == 3
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "independent_stage_reliability"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(373, 373), (391, 391)]
    assert provenance.source_refs[0].section_label == "C16-M01"
    assert provenance.source_refs[1].section_label == "solved exercise"
    text = " ".join(provenance.limitations)
    assert "C16-M01" in text and "373" in text and "391" in text
    assert "independent" in text and "no recovery" in text and "supplementary" in text
    assert f"Numerator is {_NUMERATOR}." in text
    assert f"Denominator is {_DENOMINATOR}." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch16.independent_stage_reliability_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference is not None
    assert _NUMERATOR in passed[0].evidence_reference
    assert _DENOMINATOR in passed[0].evidence_reference
    exported = _export(application, primary.run_id, "exports/session-a/stage-reliability.json")
    tiny_export = _export(application, tiny.run_id, "exports/session-a/stage-tiny.json")
    assert _NUMERATOR in exported and _DENOMINATOR in exported
    assert f"1e-32|1|{10**32}|" in tiny_export
    assert application.stage_handler.calls == 3
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-stages.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.stage_handler.calls == 3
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
