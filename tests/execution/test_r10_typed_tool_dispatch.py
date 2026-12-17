"""Packaged catalog, coordinator, replay, and export for typed tool dispatch."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch10.typed_tool_dispatch"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "tool_name": "add_numbers",
        "arguments": {"a": 17, "b": 25},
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


def test_r10_dispatch_discovery_and_an_oversized_name_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert next(item for item in discovered if item.experiment_id == _EXPERIMENT).experiment_version == "0.1.0"
    chapter10 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_10")
    assert chapter10.experiment_ids[0] == _EXPERIMENT
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("oversized", tool_name="n" * 17),
    )
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.dispatch_handler.calls == 0
    assert application.dispatch_handler.mock_calls == 0
    assert application.repair_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r10_dispatch_replays_and_exports_all_four_outcomes() -> None:
    application = compose()
    verified = application.coordinator.submit("session-a", _request("verified"))
    assert verified.state == "succeeded"
    assert verified.result is not None and verified.resolved_request is not None
    assert _scalar(verified, "outcome") == 4
    assert _scalar(verified, "tool_code") == 1
    assert _scalar(verified, "validation_state") == 2
    assert _scalar(verified, "authorization_state") == 2
    assert _scalar(verified, "dispatch_count") == 1
    assert _scalar(verified, "observation") == 42
    assert application.dispatch_handler.calls == 1
    assert application.dispatch_handler.mock_calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("verified"))
    assert replay.run_id == verified.run_id
    assert replay.result == verified.result
    assert application.dispatch_handler.calls == 1
    assert application.dispatch_handler.mock_calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = verified.result.provenance
    assert provenance.evidence_scope == "typed_tool_dispatch"
    assert provenance.resolved_inputs_digest == verified.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(229, 229), (230, 233), (232, 232), (246, 246)]
    assert provenance.source_refs[0].section_label == "C10-M01 Tool use"
    assert provenance.source_refs[2].code_ids == ("Code 10.1.py",)
    assert provenance.source_refs[3].code_ids == ("Code 10.8.pseudo",)
    text = " ".join(provenance.limitations)
    assert "229" in text and "230" in text and "232" in text and "246" in text
    assert "C10-M01" in text and "C10-M02" in text and "C10-A02" in text
    assert "supplementary" in text and "add_numbers" in text and "send_email" in text
    assert "Tool is add_numbers." in text
    assert "request digest" in text
    passed = [
        check
        for check in verified.result.checks
        if check.check_id == "ch10.typed_tool_dispatch_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("tool-resolution consistency")
    runs = {"verified": verified}
    runs["invalid"] = application.coordinator.submit(
        "session-a",
        _request("invalid", arguments={"a": True, "b": 25}),
    )
    runs["denied"] = application.coordinator.submit(
        "session-a",
        _request(
            "denied",
            tool_name="send_email",
            arguments={"to": "a@b.c", "subject": "hi", "body": "note"},
        ),
    )
    runs["unknown"] = application.coordinator.submit(
        "session-a",
        _request("unknown", tool_name="lookup"),
    )
    assert _scalar(runs["invalid"], "outcome") == 2
    assert _scalar(runs["invalid"], "dispatch_count") == 0
    assert all(item.output_id != "observation" for item in runs["invalid"].result.outputs)
    assert _scalar(runs["denied"], "outcome") == 3
    assert _scalar(runs["denied"], "authorization_state") == 1
    assert _scalar(runs["denied"], "dispatch_count") == 0
    assert _scalar(runs["unknown"], "outcome") == 1
    assert _scalar(runs["unknown"], "validation_state") == 0
    assert _scalar(runs["unknown"], "dispatch_count") == 0
    for name, run in runs.items():
        assert run.result is not None
        exported_text = _export(application, "session-a", run.run_id, name)
        exported = ExportEnvelope.model_validate(json.loads(exported_text))
        assert exported.provenance == run.result.provenance
        assert exported.results.outputs == run.result.outputs
        assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert exported.normalized_parameters["tool_name"] == "lookup"
    assert application.dispatch_handler.calls == 4
    assert application.dispatch_handler.mock_calls == 1
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            verified.run_id,
            "exports/stolen-tool-dispatch.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.dispatch_handler.calls == 4
    assert application.dispatch_handler.mock_calls == 1
    assert application.repair_handler.calls == 0
    assert application.runtime.acquire_count == 4  # type: ignore[attr-defined]
