"""Packaged catalog, coordinator, replay, and export for the composite score."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch16.gated_e2e_composite_score"
_KEYS = (
    "task_success",
    "tool_reliability",
    "memory_quality",
    "policy_compliance",
    "cost",
    "latency",
)
_METRICS = (9000, 8000, 7000, 10000, 2000, 3000)
_WEIGHTS = (3000, 2000, 2000, 3000, 1000, 1000)


def _object(keys: tuple[str, ...], values: tuple[object, ...]) -> dict[str, object]:
    return dict(zip(keys, values, strict=True))


def _request(action_id: str, gates: tuple[bool, ...], **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "metrics_bps": _object(_KEYS, _METRICS),
        "weights_bps": _object(_KEYS, _WEIGHTS),
        "required_gates": _object(("safety", "privacy", "authorization"), gates),
    }
    values.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar


def test_r16_composite_discovery_and_a_false_gate_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter16 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_16")
    assert chapter16.experiment_ids[4] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    metrics = _object(_KEYS, _METRICS)
    del metrics["latency"]
    weights = _object(_KEYS, _WEIGHTS)
    weights["cost"] = True
    rejected = (
        application.coordinator.submit("session-a", _request("missing", (False, True, True), metrics_bps=metrics)),
        application.coordinator.submit("session-a", _request("coercive", (False, True, False), weights_bps=weights)),
        application.coordinator.submit("session-a", _request("extra", (True, False, True), note=1)),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected)
    assert application.composite_handler.calls == 0
    assert application.etl_handler.calls == 0
    assert application.workflow_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r16_composite_replays_and_exports_the_score() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", (True, True, True)))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "status").value == 1
    assert _scalar(primary, "numerator").value == 82_000_000
    assert _scalar(primary, "denominator").value == 100_000_000
    assert _scalar(primary, "diagnostic_score").value == 0.82
    assert type(_scalar(primary, "diagnostic_score").value) is float
    assert _scalar(primary, "failed_gate_count").value == 0
    terms = {item.output_id: item for item in primary.result.outputs}["terms"].table
    assert terms is not None
    assert [row[0].value for row in terms.rows] == [
        27000000,
        16000000,
        14000000,
        30000000,
        -2000000,
        -3000000,
    ]
    assert application.composite_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", (True, True, True)))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.composite_handler.calls == 1
    blocked = application.coordinator.submit("session-a", _request("blocked", (False, True, False)))
    assert blocked.state == "succeeded"
    assert _scalar(blocked, "status").value == 2
    assert _scalar(blocked, "numerator").value == 82_000_000
    assert _scalar(blocked, "diagnostic_score").value == 0.82
    assert _scalar(blocked, "failed_gate_count").value == 2
    flags = {item.output_id: item for item in blocked.result.outputs}["gate_failures"].table
    assert flags is not None
    assert [row[0].value for row in flags.rows] == [1, 0, 1]
    assert application.composite_handler.calls == 2
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "gated_e2e_composite_score"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(390, 390)]
    assert provenance.source_refs[0].section_label == "C16-M11"
    text = " ".join(provenance.limitations)
    assert "C16-M11" in text and "390" in text and "supplementary" in text
    assert "Status is admissible." in text
    assert "Numerator is 82000000." in text
    assert "Diagnostic score is 0.82." in text
    assert "Failed gates are absent." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch16.gated_e2e_composite_score_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference is not None
    assert passed[0].evidence_reference.startswith(
        "admissible|82000000|0.82|27000000,16000000,14000000,30000000,-2000000,-3000000|"
    )
    exported = _export(application, primary.run_id, "exports/session-a/composite-score.json")
    assert "admissible|82000000|0.82|" in exported
    assert application.composite_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-score.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.composite_handler.calls == 2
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
