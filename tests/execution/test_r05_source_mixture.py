"""Packaged catalog, coordinator, replay, and export for source-mixture planning."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch04.source_mixture_budget"


def _request(
    action_id: str,
    *,
    masses: list[int] | None = None,
    alpha: float = 0.0,
    budget: int = 9,
) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "masses": [0, 1, 9] if masses is None else masses,
            "alpha": alpha,
            "budget": budget,
        },
    )


def test_r05_mixture_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    mixture = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert mixture.experiment_version == "0.1.0"
    chapter4 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_04")
    assert _EXPERIMENT in chapter4.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", masses=[0, 0]))
    over_limit = application.coordinator.submit("session-a", _request("long", masses=[1] * 9))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.mixture_handler.calls == 0
    assert application.minhash_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_mixture_submit_replays_and_exports_integer_allocations() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("plan"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    plan = outputs["source_plan"].table
    assert plan is not None and len(plan.rows) == 3
    assert [row[0].value for row in plan.rows] == [0, 1, 2]
    assert [row[1].value for row in plan.rows] == [0, 1, 9]
    assert [row[4].value for row in plan.rows] == [0, 5, 4]
    assert sum(row[4].value for row in plan.rows) == 9
    assert plan.rows[0][2].value == 0.0 and plan.rows[0][3].value == 0.0
    assert outputs["budget"].scalar is not None and outputs["budget"].scalar.value == 9
    assert outputs["positive_count"].scalar is not None and outputs["positive_count"].scalar.value == 2
    assert all(cell.state == "finite" for row in plan.rows for cell in row)
    assert application.mixture_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("plan"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.mixture_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_source_mixture_budget"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [96, 96]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [97, 97]
    assert provenance.source_refs[0].section_label == "C04-M04 Source mixture probabilities"
    text = " ".join(provenance.limitations)
    assert "supplementary" in text
    assert "exact unit weights" in text
    assert "binary64" in text
    assert "earliest input index" in text
    assert "request digest" in text
    assert "Source count is 3." in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch04.source_mixture_budget_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/source-mixture.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.normalized_parameters["masses"] == [0, 1, 9]
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body
    assert '"value":0' in body or '"value": 0' in body
    assert application.mixture_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-source-mixture.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.mixture_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
