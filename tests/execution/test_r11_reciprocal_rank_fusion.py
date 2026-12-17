"""Packaged catalog, coordinator, replay, and export for rank fusion."""

import json
import math
from fractions import Fraction

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch11.reciprocal_rank_fusion"
_LISTS = [["A", "B", "C"], ["B", "D", "A"]]


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {"ranked_lists": [list(items) for items in _LISTS], "k": 60}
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


def _ranking(run: object) -> list[tuple[int, str, float]]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}["ranking"].table
    assert table is not None
    return [(row[0].value, row[1].reason_code, row[2].value) for row in table.rows]


def _contributions(run: object) -> list[tuple[str, int, int]]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}["contributions"].table
    assert table is not None
    return [(row[1].reason_code, row[2].value, row[3].value) for row in table.rows]


def _export(application: object, session_id: str, run_id: str, name: str) -> str:
    artifact = application.coordinator.export_run(  # type: ignore[attr-defined]
        session_id,
        run_id,
        f"exports/{session_id}/{name}.json",
    )
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    return body.decode("utf-8")


def test_r11_fusion_discovery_and_a_duplicate_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert next(item for item in discovered if item.experiment_id == _EXPERIMENT).experiment_version == "0.1.0"
    chapter11 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_11")
    assert chapter11.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("duplicate", ranked_lists=[["A", "A"]]))
    negative = application.coordinator.submit("session-a", _request("negative", k=-1))
    assert rejected.state == "rejected" and negative.state == "rejected"
    assert rejected.result is None and negative.result is None
    assert application.fusion_handler.calls == 0
    assert application.cosine_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r11_fusion_replays_and_exports_populated_and_empty_rankings() -> None:
    application = compose()
    populated = application.coordinator.submit("session-a", _request("populated"))
    assert populated.state == "succeeded"
    assert populated.result is not None and populated.resolved_request is not None
    assert [item[1] for item in _ranking(populated)] == ["B", "A", "D", "C"]
    expected = Fraction(1, 62) + Fraction(1, 61)
    assert math.isclose(_ranking(populated)[0][2], float(expected), rel_tol=1e-12, abs_tol=1e-12)
    assert _contributions(populated)[:2] == [("B", 0, 2), ("B", 1, 1)]
    assert _scalar(populated, "list_count") == 2
    assert _scalar(populated, "placement_count") == 6
    assert _scalar(populated, "unique_id_count") == 4
    assert application.fusion_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("populated"))
    assert replay.run_id == populated.run_id
    assert replay.result == populated.result
    assert application.fusion_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = populated.result.provenance
    assert provenance.evidence_scope == "reciprocal_rank_fusion"
    assert provenance.resolved_inputs_digest == populated.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(260, 260), (262, 262), (262, 262)]
    assert provenance.source_refs[0].section_label == "C11-M03"
    assert provenance.source_refs[1].section_label == "C11-A07"
    assert provenance.source_refs[2].code_ids == ("Code 11.2.py",)
    text = " ".join(provenance.limitations)
    assert "C11-M03" in text and "C11-A07" in text and "Code 11.2.py" in text
    assert "260" in text and "262" in text and "supplementary" in text
    assert "canonical ID" in text and "Damping constant is 60." in text
    assert "request digest" in text
    passed = [
        check
        for check in populated.result.checks
        if check.check_id == "ch11.reciprocal_rank_fusion_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("contribution alignment, exact counts")
    empty = application.coordinator.submit("session-a", _request("empty", ranked_lists=[], k=0))
    assert empty.state == "succeeded" and empty.result is not None
    assert _ranking(empty) == [] and _contributions(empty) == []
    assert _scalar(empty, "list_count") == 0
    assert _scalar(empty, "placement_count") == 0
    assert _scalar(empty, "unique_id_count") == 0
    for name, run in {"populated": populated, "empty": empty}.items():
        assert run.result is not None
        exported_text = _export(application, "session-a", run.run_id, name)
        exported = ExportEnvelope.model_validate(json.loads(exported_text))
        assert exported.provenance == run.result.provenance
        assert exported.results.outputs == run.result.outputs
        assert exported.normalized_parameters["k"] == run.resolved_request.parameters["k"]
        assert "NaN" not in exported_text and "Infinity" not in exported_text
        assert _finite(exported_text)
    assert "B" in _export(application, "session-a", populated.run_id, "populated-again")
    assert application.fusion_handler.calls == 2
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            populated.run_id,
            "exports/stolen-fusion.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.fusion_handler.calls == 2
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
