"""Packaged catalog, coordinator, replay, and export for token windows."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch11.overlapping_token_windows"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "source_id": "src",
        "token_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        "w": 5,
        "o": 1,
    }
    parameters.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=parameters,
    )


def _scalar(run: object, output_id: str) -> int:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None
    return scalar.value


def _export(application: object, session_id: str, run_id: str, name: str) -> str:
    artifact = application.coordinator.export_run(  # type: ignore[attr-defined]
        session_id,
        run_id,
        f"exports/{session_id}/{name}.json",
    )
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    return body.decode("utf-8")


def test_r11_window_discovery_and_an_oversized_request_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert next(item for item in discovered if item.experiment_id == _EXPERIMENT).experiment_version == "0.1.0"
    chapter11 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_11")
    assert chapter11.experiment_ids[0] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("wide", w=9))
    unknown = application.coordinator.submit("session-a", _request("overlap", o=5))
    assert rejected.state == "rejected" and unknown.state == "rejected"
    assert rejected.result is None and unknown.result is None
    assert application.window_handler.calls == 0
    assert application.redacted_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r11_window_replays_and_exports_populated_and_empty_inputs() -> None:
    application = compose()
    populated = application.coordinator.submit("session-a", _request("populated"))
    assert populated.state == "succeeded"
    assert populated.result is not None and populated.resolved_request is not None
    assert _scalar(populated, "chunk_count") == 3
    assert _scalar(populated, "input_token_count") == 12
    assert _scalar(populated, "emitted_token_count") == 14
    assert _scalar(populated, "overlap_overhead") == 2
    assert _scalar(populated, "stride") == 4
    assert application.window_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("populated"))
    assert replay.run_id == populated.run_id
    assert replay.result == populated.result
    assert application.window_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = populated.result.provenance
    assert provenance.evidence_scope == "overlapping_token_windows"
    assert provenance.resolved_inputs_digest == populated.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(254, 258), (254, 258), (257, 258)]
    assert provenance.source_refs[0].section_label == "C11-A03"
    assert provenance.source_refs[1].section_label == "C11-A05"
    assert provenance.source_refs[2].code_ids == ("Code 11.1.py",)
    text = " ".join(provenance.limitations)
    assert "254" in text and "258" in text and "257" in text
    assert "C11-A03" in text and "C11-A05" in text and "Code 11.1.py" in text
    assert "supplementary" in text and "Source is src." in text
    assert "0,1,2,3,4,5,6,7,8,9,10,11" in text and "request digest" in text
    passed = [
        check
        for check in populated.result.checks
        if check.check_id == "ch11.overlapping_token_windows_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("source preservation, ordered half-open spans")
    empty = application.coordinator.submit("session-a", _request("empty", token_ids=[]))
    assert empty.state == "succeeded" and empty.result is not None
    assert _scalar(empty, "chunk_count") == 0
    assert _scalar(empty, "emitted_token_count") == 0
    assert _scalar(empty, "overlap_overhead") == 0
    for name, run in {"populated": populated, "empty": empty}.items():
        assert run.result is not None
        exported_text = _export(application, "session-a", run.run_id, name)
        exported = ExportEnvelope.model_validate(json.loads(exported_text))
        assert exported.provenance == run.result.provenance
        assert exported.results.outputs == run.result.outputs
        assert "NaN" not in exported_text and "Infinity" not in exported_text
        assert _finite(exported_text)
    assert "Source is src." in _export(application, "session-a", empty.run_id, "empty-again")
    assert application.window_handler.calls == 2
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            populated.run_id,
            "exports/stolen-windows.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.window_handler.calls == 2
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]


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
