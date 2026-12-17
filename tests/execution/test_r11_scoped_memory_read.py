"""Packaged catalog, coordinator, replay, and export for scoped memory."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest
from utm_lab.estimates.scoped_memory_read import FIXTURE

_EXPERIMENT = "ch11.scoped_memory_read"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {"scope": "scope_a", "as_of": 9}
    parameters.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=parameters,
    )


def _ids(run: object) -> list[str]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}["records"].table
    assert table is not None
    return [row[1].reason_code for row in table.rows]


def _count(run: object) -> int:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}["returned_count"].scalar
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


def _excluded(text: str, returned: set[str]) -> None:
    for record in FIXTURE:
        if record.record_id in returned:
            assert record.record_id in text and record.content in text
        else:
            assert record.record_id not in text and record.content not in text


def test_r11_scoped_discovery_and_a_bad_tick_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter11 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_11")
    assert chapter11.experiment_ids[4] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("tick", as_of=17))
    unknown = application.coordinator.submit("session-a", _request("scope", scope="scope_d"))
    assert rejected.state == "rejected" and unknown.state == "rejected"
    assert rejected.result is None and unknown.result is None
    assert application.scoped_handler.calls == 0
    assert application.prefix_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r11_scoped_replays_and_exports_every_scope() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _ids(primary) == ["a_current", "a_stable"]
    assert _count(primary) == 2
    assert application.scoped_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.scoped_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "scoped_memory_read"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(265, 268), (265, 268), (268, 268)]
    assert provenance.source_refs[0].section_label == "C11-A10"
    assert provenance.source_refs[1].section_label == "C11-A11"
    assert provenance.source_refs[2].section_label == "Figure 11.4"
    text = " ".join(provenance.limitations)
    assert "C11-A10" in text and "C11-A11" in text and "Figure 11.4" in text
    assert "265" in text and "268" in text and "supplementary" in text
    assert "scoped-memory-fixture-v1" in text and "request digest" in text
    assert "Scope selector is scope_a." in text and "Tick is 9." in text
    _excluded(text, set())
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch11.scoped_memory_read_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("exact scope matching, verified status")
    check_text = " ".join(
        part
        for check in primary.result.checks
        for part in (check.expected_summary, check.actual_summary, check.reason or "")
    )
    _excluded(check_text, set())
    beta = application.coordinator.submit("session-a", _request("beta", scope="scope_b"))
    empty = application.coordinator.submit("session-a", _request("empty", scope="scope_c"))
    assert beta.state == "succeeded" and empty.state == "succeeded"
    assert _ids(beta) == ["b_current"] and _count(beta) == 1
    assert _ids(empty) == [] and _count(empty) == 0
    runs = {
        "scope-a": (primary, {"a_current", "a_stable"}),
        "scope-b": (beta, {"b_current"}),
        "scope-c": (empty, set()),
    }
    for name, (run, returned) in runs.items():
        assert run.result is not None
        exported_text = _export(application, "session-a", run.run_id, name)
        exported = ExportEnvelope.model_validate(json.loads(exported_text))
        assert exported.provenance == run.result.provenance
        assert exported.results.outputs == run.result.outputs
        assert "NaN" not in exported_text and "Infinity" not in exported_text
        assert _finite(exported_text)
        _excluded(exported_text, returned)
        committed = json.dumps(run.result.model_dump(mode="json"), ensure_ascii=True)
        _excluded(committed, returned)
    assert application.scoped_handler.calls == 3
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-memory.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.scoped_handler.calls == 3
    assert application.runtime.acquire_count == 3  # type: ignore[attr-defined]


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
