"""Packaged catalog, coordinator, replay, and export for temperature softmax."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appc.temperature_softmax_and_greedy"
_IDS = [7, 3]
_LOGITS = [1000, -1000]
_EVIDENCE = "7:1000;3:-1000|0.001|1.0;0.0|0.0;-2000000.0|7|7|3"


def _request(action_id: str, logits: list[int], temperature_milli: int) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "vocabulary_ids": _IDS,
            "logits": logits,
            "temperature_milli": temperature_milli,
        },
    )


def test_ra_softmax_discovery_and_zero_temperature_acquires_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    match = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert match.experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_C")
    assert appendix.experiment_ids[4] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", _LOGITS, 0))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.softmax_handler.calls == 0
    assert application.information_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_softmax_replay_exports_underflow_and_log_probabilities() -> None:
    application = compose()
    identifiers = list(_IDS)
    logits = list(_LOGITS)
    primary = application.coordinator.submit(
        "session-a",
        RunRequest(
            contract_schema_version="0.1.0",
            action_id="primary",
            experiment_id=_EXPERIMENT,
            experiment_version="0.1.0",
            mode="A",
            parameter_overrides={
                "vocabulary_ids": identifiers,
                "logits": logits,
                "temperature_milli": 1,
            },
        ),
    )
    assert identifiers == _IDS and logits == _LOGITS
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert outputs["temperature"].scalar.value == 0.001
    assert outputs["greedy_id"].scalar.value == 7
    probabilities = [row[2].value for row in outputs["probabilities"].table.rows]
    log_probabilities = [row[2].value for row in outputs["log_probabilities"].table.rows]
    assert probabilities == [1.0, 0.0]
    assert log_probabilities == [0.0, -2000000.0]
    underflow = [row[1].value for row in outputs["underflow_ids"].table.rows]
    assert underflow == [3]
    assert application.softmax_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", [1000, -1000], 1))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.softmax_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "temperature_softmax_and_greedy"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(510, 512), (512, 512)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AC-M12-AC-M14", "Figure C.6"]
    text = " ".join(provenance.limitations)
    assert "AC-M12" in text and "AC-M14" in text and "510" in text and "512" in text
    assert "Figure C.6" in text and "thousandth-unit" in text and "binary64 underflow" in text
    assert "Underflow ids are 3." in text and "Log probabilities are 0.0;-2000000.0." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appc.temperature_softmax_and_greedy_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/temperature-softmax.json")
    assert _finite(exported)
    assert "-2000000.0" in exported and '"value":0.0' in exported
    assert "Underflow ids are 3." in exported and '"value":3' in exported
    assert '"state":"unavailable"' not in exported
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-temperature-softmax.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.softmax_handler.calls == 1
    assert application.information_handler.calls == 0
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


def _export(application: object, run_id: str, key: str) -> str:
    artifact = application.coordinator.export_run("session-a", run_id, key)  # type: ignore[attr-defined]
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(text))
    assert exported.provenance is not None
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
