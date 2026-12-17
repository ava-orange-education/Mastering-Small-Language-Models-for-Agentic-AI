"""Packaged catalog, coordinator, replay, and export for bucketed KL."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch06.topk_bucketed_kl"


def _parameters(k: int) -> dict[str, object]:
    return {
        "teacher_logits": [math.log(3), math.log(2), math.log(1)],
        "student_logits": [math.log(3), math.log(1), math.log(2)],
        "teacher_vocab": [30, 10, 20],
        "student_vocab": [30, 10, 20],
        "k": k,
        "temperature": 1,
    }


def _request(action_id: str, k: int = 1, **overrides: object) -> RunRequest:
    parameters = _parameters(k)
    parameters.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=parameters,
    )


def _value(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    assert result is not None
    outputs = {item.output_id: item for item in result.outputs}
    scalar = outputs[output_id].scalar
    assert scalar is not None
    return scalar.value


def test_r06_bucket_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    chapter6 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_06")
    assert _EXPERIMENT in chapter6.experiment_ids
    assert "ch06.temperature_scaled_distillation" in chapter6.experiment_ids
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", teacher_logits=[]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.bucket_handler.calls == 0
    assert application.distillation_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r06_bucket_submit_replays_and_exports_both_widths() -> None:
    application = compose()
    full = math.log(2) / 6
    partial = application.coordinator.submit("session-a", _request("partial", 1))
    assert partial.state == "succeeded"
    assert partial.result is not None and partial.resolved_request is not None
    assert _value(partial, "residual_present") == 1
    assert math.isclose(_value(partial, "full_kl"), full, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert math.isclose(_value(partial, "bucketed_kl"), 0.0, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert math.isclose(_value(partial, "kl_difference"), full, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    retained = next(item for item in partial.result.outputs if item.output_id == "retained")
    assert retained.table is not None
    assert [row[1].value for row in retained.table.rows] == [30]
    assert application.bucket_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("partial", 1))
    assert replay.run_id == partial.run_id
    assert replay.result == partial.result
    assert application.bucket_handler.calls == 1
    provenance = partial.result.provenance
    assert provenance.evidence_scope == "analytical_topk_bucketed_kl"
    assert provenance.resolved_inputs_digest == partial.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [142, 150]
    text = " ".join(provenance.limitations)
    assert "C06-M03" in text and "142" in text and "150" in text
    assert "Temperature is 1" in text or "Temperature is 1.0" in text
    assert "earliest" in text
    assert "residual" in text
    assert "binary64" in text
    assert "request digest" in text
    assert "supplied order" in text
    passed = [
        check
        for check in partial.result.checks
        if check.check_id == "ch06.topk_bucketed_kl_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    partial_artifact = application.coordinator.export_run(
        "session-a",
        partial.run_id,
        "exports/session-a/topk-bucketed-kl-k1.json",
    )
    partial_body = application.storage.read(partial_artifact.storage_key)
    assert partial_body is not None
    partial_text = partial_body.decode("utf-8")
    partial_export = ExportEnvelope.model_validate(json.loads(partial_text))
    assert partial_export.provenance == provenance
    assert "NaN" not in partial_text and "Infinity" not in partial_text
    assert partial_export.normalized_parameters["teacher_vocab"] == [30, 10, 20]
    residual = next(item for item in partial_export.results.outputs if item.output_id == "residual")
    assert residual.table is not None and len(residual.table.rows) == 1
    complete = application.coordinator.submit("session-a", _request("complete", 3))
    assert complete.state == "succeeded" and complete.result is not None
    assert _value(complete, "residual_present") == 0
    assert math.isclose(_value(complete, "bucketed_kl"), full, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert application.bucket_handler.calls == 2
    complete_artifact = application.coordinator.export_run(
        "session-a",
        complete.run_id,
        "exports/session-a/topk-bucketed-kl-k3.json",
    )
    complete_body = application.storage.read(complete_artifact.storage_key)
    assert complete_body is not None
    complete_export = ExportEnvelope.model_validate(json.loads(complete_body.decode("utf-8")))
    complete_residual = next(item for item in complete_export.results.outputs if item.output_id == "residual")
    assert complete_residual.table is not None and len(complete_residual.table.rows) == 0
    assert "NaN" not in complete_body.decode("utf-8")
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            partial.run_id,
            "exports/stolen-bucketed-kl.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.bucket_handler.calls == 2
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
