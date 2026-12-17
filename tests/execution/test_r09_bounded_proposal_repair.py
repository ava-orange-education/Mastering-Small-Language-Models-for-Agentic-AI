"""Packaged catalog, coordinator, replay, and export for proposal repair."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch09.bounded_proposal_repair"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "base_cents": 15000,
        "discount_bps": 1500,
        "initial_proposed_cents": 12749,
        "revisions": [12748, 12750, 12751],
        "max_revisions": 2,
        "repair_budget": 2,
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


def _column(run: object, index: int) -> list[int]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}["trace"].table
    assert table is not None
    return [row[index].value for row in table.rows]


def _scalar(run: object, output_id: str) -> int:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None
    return scalar.value


def test_r09_repair_discovery_and_a_rejected_script_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    repair = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert repair.experiment_version == "0.1.0"
    chapter9 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_09")
    assert chapter9.experiment_ids == (
        "ch09.discount_proposal_verification",
        "ch09.dependency_gated_tasks",
        "ch09.masked_categorical_distribution",
        _EXPERIMENT,
    )
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request(
            "rejected",
            initial_proposed_cents=12750,
            revisions=[10**400],
            max_revisions=0,
            repair_budget=0,
        ),
    )
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.repair_handler.calls == 0
    assert application.repair_handler.verification_calls == 0
    assert application.discount_handler.calls == 0
    assert application.masked_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r09_repair_submit_replays_and_exports_verified_and_unverified_runs() -> None:
    application = compose()
    run = application.coordinator.submit("session-a", _request("verified"))
    assert run.state == "succeeded"
    assert run.result is not None and run.resolved_request is not None
    assert _column(run, 1) == [12749, 12748, 12750]
    assert _column(run, 2) == [-1, -2, 0]
    assert _scalar(run, "expected_final_cents") == 12750
    assert _scalar(run, "validation_count") == 3
    assert _scalar(run, "revisions_used") == 2
    assert _scalar(run, "remaining_budget") == 0
    assert _scalar(run, "goal_verified") == 1
    assert _scalar(run, "stop_reason") == 1
    assert _scalar(run, "accepted_price") == 12750
    assert application.repair_handler.calls == 1
    assert application.repair_handler.verification_calls == 3
    assert application.discount_handler.calls == 0
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("verified"))
    assert replay.run_id == run.run_id
    assert replay.result == run.result
    assert application.repair_handler.calls == 1
    assert application.repair_handler.verification_calls == 3
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = run.result.provenance
    assert provenance.evidence_scope == "bounded_proposal_repair"
    assert provenance.resolved_inputs_digest == run.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(222, 222), (215, 218)]
    assert provenance.source_refs[0].section_label == "Chapter 9 §5 C09-M07"
    assert provenance.source_refs[1].section_label == "C09-A03 Discount calculation"
    text = " ".join(provenance.limitations)
    assert "222" in text and "215" in text and "C09-M07" in text and "C09-A03" in text
    assert "supplementary" in text and "half-up" in text
    assert "revision_limit" in text and "budget_exhausted" in text and "script_exhausted" in text
    assert "Initial proposal is 12749." in text
    assert "Revisions are 12748, 12750, 12751." in text
    assert "request digest" in text
    passed = [
        check
        for check in run.result.checks
        if check.check_id == "ch09.bounded_proposal_repair_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("ordered trace integrity")
    artifact = application.coordinator.export_run(
        "session-a",
        run.run_id,
        "exports/session-a/proposal-repair-verified.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == provenance
    assert exported.results.outputs == run.result.outputs
    assert exported.normalized_parameters["revisions"] == [12748, 12750, 12751]
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.repair_handler.calls == 1
    assert application.repair_handler.verification_calls == 3
    limited = application.coordinator.submit("session-a", _request("limited", max_revisions=1))
    assert limited.state == "succeeded"
    assert limited.result is not None
    assert _column(limited, 1) == [12749, 12748]
    assert _scalar(limited, "goal_verified") == 0
    assert _scalar(limited, "stop_reason") == 2
    assert _scalar(limited, "remaining_budget") == 1
    assert all(item.output_id != "accepted_price" for item in limited.result.outputs)
    limited_artifact = application.coordinator.export_run(
        "session-a",
        limited.run_id,
        "exports/session-a/proposal-repair-limited.json",
    )
    limited_body = application.storage.read(limited_artifact.storage_key)
    assert limited_body is not None
    limited_text = limited_body.decode("utf-8")
    limited_export = ExportEnvelope.model_validate(json.loads(limited_text))
    assert limited_export.provenance == limited.result.provenance
    assert limited_export.results.outputs == limited.result.outputs
    assert "NaN" not in limited_text and "Infinity" not in limited_text
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            run.run_id,
            "exports/stolen-proposal-repair.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.repair_handler.calls == 2
    assert application.repair_handler.verification_calls == 5
    assert application.discount_handler.calls == 0
    assert application.masked_handler.calls == 0
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
