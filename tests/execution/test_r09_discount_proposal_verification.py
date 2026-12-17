"""Packaged catalog, coordinator, replay, and export for discount verification."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch09.discount_proposal_verification"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "base_cents": 15000,
        "discount_bps": 1500,
        "proposed_final_cents": 12750,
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


def test_r09_discount_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(
        item.experiment_id == _EXPERIMENT and item.experiment_version == "0.1.0"
        for item in discovered
    )
    chapter9 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_09")
    assert chapter9.experiment_ids[0] == _EXPERIMENT
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("bad", discount_bps=10001),
    )
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.discount_handler.calls == 0
    assert application.planner_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r09_discount_submit_replays_and_exports_match_and_mismatch() -> None:
    application = compose()
    run = application.coordinator.submit("session-a", _request("match"))
    assert run.state == "succeeded"
    assert run.result is not None and run.resolved_request is not None
    assert _scalar(run, "expected_final_cents") == 12750
    assert _scalar(run, "signed_difference") == 0
    assert _scalar(run, "matches") == 1
    assert application.discount_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("match"))
    assert replay.run_id == run.run_id
    assert replay.result == run.result
    assert application.discount_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = run.result.provenance
    assert provenance.evidence_scope == "discount_proposal_verification"
    assert provenance.resolved_inputs_digest == run.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(215, 218), (216, 216)]
    labels = [ref.section_label for ref in provenance.source_refs]
    assert labels == ["C09-A03 Discount calculation", "Code 9.1.py"]
    assert provenance.source_refs[1].code_ids == ("Code 9.1.py",)
    text = " ".join(provenance.limitations)
    assert "215" in text and "218" in text and "216" in text
    assert "C09-A03" in text and "Code 9.1.py" in text
    assert "supplementary policies" in text
    assert "half-up" in text and "basis points" in text and "cents" in text
    assert "Base is 15000 cents." in text
    assert "request digest" in text
    passed = [
        check
        for check in run.result.checks
        if check.check_id == "ch09.discount_proposal_verification_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        run.run_id,
        "exports/session-a/discount-match.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == provenance
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert "12750" in exported_text
    failed = application.coordinator.submit(
        "session-a",
        _request("mismatch", proposed_final_cents=12749),
    )
    assert failed.state == "succeeded"
    assert failed.result is not None
    assert _scalar(failed, "expected_final_cents") == 12750
    assert _scalar(failed, "signed_difference") == -1
    assert _scalar(failed, "matches") == 0
    failed_artifact = application.coordinator.export_run(
        "session-a",
        failed.run_id,
        "exports/session-a/discount-mismatch.json",
    )
    failed_body = application.storage.read(failed_artifact.storage_key)
    assert failed_body is not None
    failed_text = failed_body.decode("utf-8")
    failed_export = ExportEnvelope.model_validate(json.loads(failed_text))
    assert failed_export.provenance == failed.result.provenance
    assert "NaN" not in failed_text and "Infinity" not in failed_text
    assert "-1" in failed_text
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            run.run_id,
            "exports/stolen-discount.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.discount_handler.calls == 2
    assert application.planner_handler.calls == 0
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
