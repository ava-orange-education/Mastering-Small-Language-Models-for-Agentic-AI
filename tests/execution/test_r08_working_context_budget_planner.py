"""Packaged catalog, coordinator, replay, and export for the context planner."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch08.working_context_budget_planner"
_ITEMS = [
    [10, 3, 0],
    [20, 2, 0],
    [30, 5, 9],
    [40, 3, 5],
    [50, 1, 5],
    [60, 1, 1],
]


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "capacity": 14,
        "generation_reserve": 3,
        "overhead": 2,
        "items": [list(record) for record in _ITEMS],
        "required": [10, 20],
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


def _ids(run: object, output_id: str) -> list[object]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    assert table is not None
    return [row[0].value for row in table.rows]


def test_r08_planner_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(
        item.experiment_id == _EXPERIMENT and item.experiment_version == "0.1.0"
        for item in discovered
    )
    chapter8 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_08")
    assert chapter8.experiment_ids == (
        "ch08.mock_agent_loop",
        "ch08.bounded_retry_diagnostic",
        _EXPERIMENT,
    )
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("reserve", capacity=4))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.planner_handler.calls == 0
    assert application.bounded_handler.calls == 0
    assert application.mock_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r08_planner_submit_replays_and_exports_feasible_and_over_budget() -> None:
    application = compose()
    run = application.coordinator.submit("session-a", _request("plan"))
    assert run.state == "succeeded"
    assert run.result is not None and run.resolved_request is not None
    assert _scalar(run, "status") == 1
    assert _scalar(run, "item_budget") == 9
    assert _scalar(run, "required_cost") == 5
    assert _scalar(run, "deficit") == 0
    assert _scalar(run, "used") == 9
    assert _scalar(run, "remaining") == 0
    assert _ids(run, "selected") == [10, 20, 40, 50]
    assert _ids(run, "omitted_optional") == [30, 60]
    assert application.planner_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("plan"))
    assert replay.run_id == run.run_id
    assert replay.result == run.result
    assert application.planner_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = run.result.provenance
    assert provenance.evidence_scope == "working_context_budget_planner"
    assert provenance.resolved_inputs_digest == run.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(198, 199), (198, 198)]
    labels = [ref.section_label for ref in provenance.source_refs]
    assert labels == ["C08-W03 Working-context budget", "C08-A05 Figure 8.5"]
    text = " ".join(provenance.limitations)
    assert "198" in text and "199" in text
    assert "C08-W03" in text and "C08-A05" in text and "Figure 8.5" in text
    assert "supplementary" in text
    assert "caller-supplied" in text
    assert "earliest original input position" in text
    assert "Required ids are 10, 20." in text
    assert "request digest" in text
    passed = [
        check
        for check in run.result.checks
        if check.check_id == "ch08.working_context_budget_planner_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        run.run_id,
        "exports/session-a/working-context-pass.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == provenance
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert "10" in exported_text and "40" in exported_text
    failed = application.coordinator.submit("session-a", _request("over", capacity=9))
    assert failed.state == "succeeded"
    assert failed.result is not None
    assert _scalar(failed, "status") == 2
    assert _scalar(failed, "item_budget") == 4
    assert _scalar(failed, "required_cost") == 5
    assert _scalar(failed, "deficit") == 1
    assert {item.output_id for item in failed.result.outputs}.isdisjoint(
        {"selected", "omitted_optional", "used", "remaining"}
    )
    failed_artifact = application.coordinator.export_run(
        "session-a",
        failed.run_id,
        "exports/session-a/working-context-over.json",
    )
    failed_body = application.storage.read(failed_artifact.storage_key)
    assert failed_body is not None
    failed_text = failed_body.decode("utf-8")
    failed_export = ExportEnvelope.model_validate(json.loads(failed_text))
    assert failed_export.provenance == failed.result.provenance
    assert "NaN" not in failed_text and "Infinity" not in failed_text
    assert '"deficit"' in failed_text
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            run.run_id,
            "exports/stolen-working-context.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.planner_handler.calls == 2
    assert application.bounded_handler.calls == 0
    assert application.mock_handler.calls == 0
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
