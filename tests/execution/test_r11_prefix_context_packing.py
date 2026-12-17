"""Packaged catalog, coordinator, replay, and export for prefix packing."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch11.prefix_context_packing"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "total_budget": 16,
        "generation_reserve": 4,
        "mandatory_prompt_cost": 5,
        "evidence_ids": ["A", "B", "C"],
        "evidence_costs": [4, 5, 2],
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


def _ids(run: object, output_id: str) -> list[str]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    assert table is not None
    return [row[-1].reason_code for row in table.rows]


def _export(application: object, session_id: str, run_id: str, name: str) -> str:
    artifact = application.coordinator.export_run(  # type: ignore[attr-defined]
        session_id,
        run_id,
        f"exports/{session_id}/{name}.json",
    )
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    return body.decode("utf-8")


def test_r11_prefix_discovery_and_an_oversized_request_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert next(item for item in discovered if item.experiment_id == _EXPERIMENT).experiment_version == "0.1.0"
    chapter11 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_11")
    assert chapter11.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("limit", mandatory_prompt_cost=13))
    suffix = application.coordinator.submit(
        "session-a",
        _request("suffix", evidence_ids=["A", "B"], evidence_costs=[4, 17]),
    )
    assert rejected.state == "rejected" and suffix.state == "rejected"
    assert rejected.result is None and suffix.result is None
    assert application.prefix_handler.calls == 0
    assert application.fusion_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r11_prefix_replays_and_exports_overflow_exact_and_empty() -> None:
    application = compose()
    overflow = application.coordinator.submit("session-a", _request("overflow"))
    assert overflow.state == "succeeded"
    assert overflow.result is not None and overflow.resolved_request is not None
    assert _ids(overflow, "selected") == ["A"]
    assert _ids(overflow, "omitted") == ["B", "C"]
    assert _ids(overflow, "first_overflow") == ["B"]
    assert _scalar(overflow, "prompt_limit") == 12
    assert _scalar(overflow, "evidence_cost") == 4
    assert _scalar(overflow, "used_prompt_cost") == 9
    assert _scalar(overflow, "unused_prompt_capacity") == 3
    assert _scalar(overflow, "generation_reserve") == 4
    assert application.prefix_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("overflow"))
    assert replay.run_id == overflow.run_id
    assert replay.result == overflow.result
    assert application.prefix_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = overflow.result.provenance
    assert provenance.evidence_scope == "prefix_context_packing"
    assert provenance.resolved_inputs_digest == overflow.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(272, 272), (272, 272)]
    assert provenance.source_refs[0].section_label == "C11-A13"
    assert provenance.source_refs[1].code_ids == ("Code 11.3.py",)
    text = " ".join(provenance.limitations)
    assert "C11-A13" in text and "Code 11.3.py" in text and "272" in text
    assert "supplementary" in text and "first overflow" in text
    assert "Total budget is 16." in text and "request digest" in text
    passed = [
        check
        for check in overflow.result.checks
        if check.check_id == "ch11.prefix_context_packing_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("exact selected-prefix and omitted-suffix ordering")
    exact = application.coordinator.submit(
        "session-a",
        _request(
            "exact",
            total_budget=15,
            generation_reserve=3,
            evidence_ids=["A", "B"],
            evidence_costs=[4, 3],
        ),
    )
    empty = application.coordinator.submit(
        "session-a",
        _request("empty", evidence_ids=[], evidence_costs=[]),
    )
    assert exact.state == "succeeded" and empty.state == "succeeded"
    assert _ids(exact, "selected") == ["A", "B"] and _ids(exact, "first_overflow") == []
    assert _scalar(exact, "used_prompt_cost") == 12 and _scalar(exact, "unused_prompt_capacity") == 0
    assert _ids(empty, "selected") == [] and _scalar(empty, "used_prompt_cost") == 5
    assert _scalar(empty, "unused_prompt_capacity") == 7
    for name, run in {"overflow": overflow, "exact": exact, "empty": empty}.items():
        assert run.result is not None
        exported_text = _export(application, "session-a", run.run_id, name)
        exported = ExportEnvelope.model_validate(json.loads(exported_text))
        assert exported.provenance == run.result.provenance
        assert exported.results.outputs == run.result.outputs
        assert "NaN" not in exported_text and "Infinity" not in exported_text
        assert _finite(exported_text)
    assert application.prefix_handler.calls == 3
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            overflow.run_id,
            "exports/stolen-prefix.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.prefix_handler.calls == 3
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
