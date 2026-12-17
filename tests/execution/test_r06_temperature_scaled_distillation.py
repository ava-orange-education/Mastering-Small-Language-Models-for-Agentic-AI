"""Packaged catalog, coordinator, replay, and export for distillation loss."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch06.temperature_scaled_distillation"


def _parameters() -> dict[str, object]:
    log_three = math.log(3)
    return {
        "teacher_logits": [[0.0, 2 * log_three], [log_three, 0.0], [2.0, 0.0]],
        "student_logits": [[0.0, 0.0], [log_three, 0.0], [0.0, 2.0]],
        "teacher_vocab": [10, 20],
        "student_vocab": [10, 20],
        "targets": [20, 10, 20],
        "mask": [True, True, False],
        "temperature": 2,
        "alpha": 0.25,
    }


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters = _parameters()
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


def test_r06_distillation_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    match = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert match.experiment_version == "0.1.0"
    chapter6 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_06")
    assert _EXPERIMENT in chapter6.experiment_ids
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", teacher_logits=[]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.distillation_handler.calls == 0
    assert application.supplied_latency_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r06_distillation_submit_replays_and_exports_losses() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("distill"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    divergence = 0.25 * math.log(0.5) + 0.75 * math.log(1.5)
    mean_ce = math.log(8 / 3) / 2
    assert _value(committed, "active_count") == 2
    assert math.isclose(_value(committed, "mean_kl"), divergence / 2, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert math.isclose(_value(committed, "kd"), 2 * divergence, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert math.isclose(_value(committed, "mean_ce"), mean_ce, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert math.isclose(
        _value(committed, "total"),  # type: ignore[arg-type]
        0.25 * mean_ce + 0.75 * (2 * divergence),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert application.distillation_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("distill"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.distillation_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "analytical_temperature_scaled_distillation"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [141, 139]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [144, 141]
    text = " ".join(provenance.limitations)
    assert "C06-M02" in text and "C06-W01" in text
    assert "forward KL(teacher||student)" in text
    assert "temperature 1" in text
    assert "true mask" in text.casefold() or "True mask" in text or "true mask entry" in text.casefold()
    assert "binary64" in text
    assert "request digest" in text
    assert "vocabulary IDs" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch06.temperature_scaled_distillation_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/temperature-scaled-distillation.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body
    assert exported.normalized_parameters["teacher_vocab"] == [10, 20]
    assert exported.normalized_parameters["student_vocab"] == [10, 20]
    assert exported.normalized_parameters["mask"] == [True, True, False]
    vocab = next(item for item in exported.results.outputs if item.output_id == "teacher_vocab")
    assert vocab.table is not None
    assert [row[1].value for row in vocab.table.rows] == [10, 20]
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-distillation.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.distillation_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
