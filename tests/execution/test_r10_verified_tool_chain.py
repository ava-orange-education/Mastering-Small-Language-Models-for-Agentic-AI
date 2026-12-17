"""Packaged catalog, coordinator, replay, and export for the mock tool chain."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch10.verified_tool_chain"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "customer_id": 1,
        "lookup_fixture": "valid",
        "risk_fixture": "threshold",
        "allow_mock_notification": True,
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


def _scalar(run: object, output_id: str) -> int | float:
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


def test_r10_chain_discovery_and_an_oversized_id_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert next(item for item in discovered if item.experiment_id == _EXPERIMENT).experiment_version == "0.1.0"
    chapter10 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_10")
    assert chapter10.experiment_ids[1] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("oversized", customer_id=1001))
    unknown = application.coordinator.submit("session-a", _request("unknown", risk_fixture="medium"))
    assert rejected.state == "rejected" and unknown.state == "rejected"
    assert rejected.result is None and unknown.result is None
    assert application.chain_handler.calls == 0
    assert application.chain_handler.mock_calls == 0
    assert application.dispatch_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r10_chain_replays_and_exports_every_outcome() -> None:
    application = compose()
    held = application.coordinator.submit("session-a", _request("held"))
    assert held.state == "succeeded"
    assert held.result is not None and held.resolved_request is not None
    assert _scalar(held, "outcome") == 3
    assert _scalar(held, "lookup_dispatches") == 1
    assert _scalar(held, "risk_dispatches") == 1
    assert _scalar(held, "notification_dispatches") == 0
    assert _scalar(held, "verified_score") == 0.8
    assert _scalar(held, "account_bound") == 1
    assert application.chain_handler.calls == 1
    assert application.chain_handler.mock_calls == 2
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("held"))
    assert replay.run_id == held.run_id
    assert replay.result == held.result
    assert application.chain_handler.calls == 1
    assert application.chain_handler.mock_calls == 2
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = held.result.provenance
    assert provenance.evidence_scope == "verified_tool_chain"
    assert provenance.resolved_inputs_digest == held.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(234, 234), (234, 234), (238, 238), (238, 238)]
    assert provenance.source_refs[0].section_label == "C10-A04"
    assert provenance.source_refs[1].section_label == "Figure 10.2"
    assert provenance.source_refs[3].code_ids == ("Code 10.4.py",)
    text = " ".join(provenance.limitations)
    assert "234" in text and "238" in text
    assert "C10-A04" in text and "Figure 10.2" in text and "C10-A09" in text
    assert "Code 10.4.py" in text and "supplementary" in text
    assert "0.8" in text and "threshold" in text and "request digest" in text
    passed = [
        check
        for check in held.result.checks
        if check.check_id == "ch10.verified_tool_chain_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("stage order, validation gating")
    runs = {"held": held}
    runs["notified"] = application.coordinator.submit(
        "session-a",
        _request("notified", risk_fixture="above", allow_mock_notification=True),
    )
    runs["denied"] = application.coordinator.submit(
        "session-a",
        _request("denied", risk_fixture="above", allow_mock_notification=False),
    )
    runs["lookup"] = application.coordinator.submit(
        "session-a",
        _request("lookup", lookup_fixture="failed", risk_fixture="above"),
    )
    runs["risk"] = application.coordinator.submit(
        "session-a",
        _request("risk", risk_fixture="nan_score"),
    )
    assert _scalar(runs["notified"], "outcome") == 5
    assert _scalar(runs["notified"], "notification_dispatches") == 1
    assert _scalar(runs["denied"], "outcome") == 4
    assert _scalar(runs["denied"], "notification_dispatches") == 0
    assert _scalar(runs["lookup"], "outcome") == 1
    assert _scalar(runs["lookup"], "risk_dispatches") == 0
    assert _scalar(runs["lookup"], "account_bound") == 0
    assert _scalar(runs["risk"], "outcome") == 2
    assert _scalar(runs["risk"], "notification_dispatches") == 0
    assert all(item.output_id != "verified_score" for item in runs["risk"].result.outputs)
    for name, run in runs.items():
        assert run.state == "succeeded" and run.result is not None
        exported_text = _export(application, "session-a", run.run_id, name)
        exported = ExportEnvelope.model_validate(json.loads(exported_text))
        assert exported.provenance == run.result.provenance
        assert exported.results.outputs == run.result.outputs
        assert "NaN" not in exported_text and "Infinity" not in exported_text
        assert _finite(exported_text)
    assert application.chain_handler.calls == 5
    assert application.chain_handler.mock_calls == 10
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            held.run_id,
            "exports/stolen-tool-chain.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.chain_handler.calls == 5
    assert application.chain_handler.mock_calls == 10
    assert application.dispatch_handler.calls == 0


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
