"""Packaged catalog, coordinator, replay, and export for gated tasks."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch09.dependency_gated_tasks"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "task_ids": [30, 10, 20, 40, 50],
        "edges": [[10, 30], [20, 30], [30, 40]],
        "outcomes": [True, True, False, True, True],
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


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    assert result is not None
    outputs = {item.output_id: item for item in result.outputs}
    scalar = outputs[output_id].scalar
    assert scalar is not None
    return scalar.value


def _column(run: object, output_id: str, index: int) -> list[object]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    assert table is not None
    return [row[index].value for row in table.rows]


def test_r09_gated_discovery_and_a_cycle_do_not_dispatch(monkeypatch) -> None:
    def fail(outcome: bool) -> bool:
        raise AssertionError(outcome)

    monkeypatch.setattr("utm_lab.estimates.dependency_gated_tasks.execute_mock", fail)
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    gated = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert gated.experiment_version == "0.1.0"
    chapter9 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_09")
    assert chapter9.experiment_ids[0] == "ch09.discount_proposal_verification"
    assert chapter9.experiment_ids[1] == _EXPERIMENT
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request(
            "cycle",
            task_ids=[30, 10, 20],
            edges=[[10, 20], [20, 10]],
            outcomes=[True, True, True],
        ),
    )
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.gated_handler.calls == 0
    assert application.gated_handler.mock_calls == 0
    assert application.discount_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r09_gated_submit_replays_and_exports_partial_and_verified_workflows() -> None:
    application = compose()
    run = application.coordinator.submit("session-a", _request("partial"))
    assert run.state == "succeeded"
    assert run.result is not None and run.resolved_request is not None
    assert _column(run, "visit_order", 0) == [10, 20, 30, 40, 50]
    assert _column(run, "dispatch_order", 0) == [10, 20, 50]
    assert _column(run, "statuses", 1) == [3, 1, 2, 3, 1]
    assert _column(run, "blocking_parents", 0) == [30, 40]
    assert _column(run, "blocking_parents", 1) == [20, 30]
    assert _scalar(run, "task_count") == 5
    assert _scalar(run, "dispatch_count") == 3
    assert _scalar(run, "verified_count") == 2
    assert _scalar(run, "failed_count") == 1
    assert _scalar(run, "blocked_count") == 2
    assert _scalar(run, "all_verified") == 0
    assert _scalar(run, "mock_invocations") == 3
    assert application.gated_handler.calls == 1
    assert application.gated_handler.mock_calls == 3
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("partial"))
    assert replay.run_id == run.run_id
    assert replay.result == run.result
    assert application.gated_handler.calls == 1
    assert application.gated_handler.mock_calls == 3
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = run.result.provenance
    assert provenance.evidence_scope == "dependency_gated_tasks"
    assert provenance.resolved_inputs_digest == run.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(220, 221)]
    assert provenance.source_refs[0].section_label == "Chapter 9 §4 C09-A07"
    text = " ".join(provenance.limitations)
    assert "220" in text and "221" in text and "C09-A07" in text
    assert "earliest declared" in text
    assert "every direct parent is verified" in text
    assert "Task ids are 30, 10, 20, 40, 50." in text
    assert "request digest" in text
    passed = [
        check
        for check in run.result.checks
        if check.check_id == "ch09.dependency_gated_tasks_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        run.run_id,
        "exports/session-a/gated-partial.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == provenance
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    verified = application.coordinator.submit(
        "session-a",
        _request("verified", outcomes=[True, True, True, True, True]),
    )
    assert verified.state == "succeeded"
    assert verified.result is not None
    assert _scalar(verified, "all_verified") == 1
    assert _scalar(verified, "dispatch_count") == 5
    assert _column(verified, "dispatch_order", 0) == [10, 20, 30, 40, 50]
    assert _column(verified, "statuses", 1) == [1, 1, 1, 1, 1]
    verified_artifact = application.coordinator.export_run(
        "session-a",
        verified.run_id,
        "exports/session-a/gated-verified.json",
    )
    verified_body = application.storage.read(verified_artifact.storage_key)
    assert verified_body is not None
    verified_text = verified_body.decode("utf-8")
    verified_export = ExportEnvelope.model_validate(json.loads(verified_text))
    assert verified_export.provenance == verified.result.provenance
    assert "NaN" not in verified_text and "Infinity" not in verified_text
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            run.run_id,
            "exports/stolen-gated-tasks.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.gated_handler.calls == 2
    assert application.gated_handler.mock_calls == 8
    assert application.discount_handler.calls == 0
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
