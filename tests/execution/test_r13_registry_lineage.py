"""Packaged catalog, coordinator, replay, and export for registry lineage."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch13.registry_lineage"
_EVIDENCE = "base,alternate,adapter,build|adapter,alternate|base,alternate,adapter"


def _request(
    action_id: str,
    parameters: dict[str, object] | None = None,
    **overrides: object,
) -> RunRequest:
    values: dict[str, object] = {
        "artifacts": [
            ["build", "adapter", "alternate"],
            ["alternate", "base"],
            ["adapter", "base"],
            ["base"],
        ],
        "target_id": "build",
    }
    if parameters is not None:
        values = dict(parameters)
    values.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def _value(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite"
    return scalar.value


def test_r13_lineage_discovery_and_a_bad_graph_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert found.experiment_version == "0.1.0"
    chapter13 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_13")
    assert chapter13.experiment_ids[1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    cycled = _request(
        "cycle",
        parameters={
            "artifacts": [
                ["build", "adapter", "alternate"],
                ["alternate", "base"],
                ["adapter", "base"],
                ["base"],
                ["left", "right"],
                ["right", "left"],
            ],
            "target_id": "build",
        },
    )
    duplicate = _request(
        "duplicate",
        parameters={
            "artifacts": [["build", "base"], ["build"]],
            "target_id": "build",
        },
    )
    missing = _request(
        "missing",
        parameters={"artifacts": [["build", "missing"], ["base"]], "target_id": "build"},
    )
    extra = _request("extra", note=1)
    oversized = _request(
        "oversized",
        parameters={
            "artifacts": [[name] for name in "abcdefghi"],
            "target_id": "a",
        },
    )
    rejected_runs = (
        application.coordinator.submit("session-a", cycled),
        application.coordinator.submit("session-a", duplicate),
        application.coordinator.submit("session-a", missing),
        application.coordinator.submit("session-a", extra),
        application.coordinator.submit("session-a", oversized),
    )
    assert all(run.state == "rejected" and run.result is None for run in rejected_runs)
    assert application.lineage_handler.calls == 0
    assert application.manifest_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r13_lineage_replays_and_exports_the_order() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary"))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _value(primary, "artifact_count") == 4
    assert _value(primary, "edge_count") == 4
    assert _value(primary, "ancestor_count") == 3
    assert application.lineage_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.lineage_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "registry_lineage"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(306, 309), (306, 309), (306, 309), (307, 308)]
    assert provenance.source_refs[0].section_label == "C13-A03"
    assert provenance.source_refs[1].section_label == "C13-A04"
    assert provenance.source_refs[2].section_label == "Chapter 13 section 2"
    assert provenance.source_refs[3].section_label == "Code 13.1.yaml"
    assert provenance.source_refs[3].code_ids == ("Code 13.1.yaml",)
    assert provenance.source_refs[0].implementation_class == "supplementary"
    text = " ".join(provenance.limitations)
    assert "C13-A03" in text and "C13-A04" in text and "306-309" in text
    assert "Code 13.1.yaml" in text and "307-308" in text and "supplementary" in text
    assert "request digest" in text
    assert "base,alternate,adapter,build" in text
    assert "adapter,alternate" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "ch13.registry_lineage_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].evidence_reference == _EVIDENCE
    artifact = application.coordinator.export_run(
        "session-a",
        primary.run_id,
        "exports/session-a/registry-lineage.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == primary.result.provenance
    assert exported.results.outputs == primary.result.outputs
    assert _EVIDENCE in exported_text
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert _finite(exported_text)
    assert application.lineage_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-lineage.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.lineage_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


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
