"""Packaged catalog, coordinator, replay, and export for hidden-state matching."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch06.projected_hidden_state_matching"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "teacher_hidden": [[0, 2], [4, 0], [1, 1]],
        "student_hidden": [[1], [2], [3]],
        "projection": [[1, -1]],
        "mask": [True, True, False],
        "epsilon": 3,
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


def test_r06_projected_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(
        item.experiment_id == _EXPERIMENT and item.experiment_version == "0.1.0"
        for item in discovered
    )
    chapter6 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_06")
    assert chapter6.experiment_ids[-1] == _EXPERIMENT
    assert chapter6.experiment_ids == (
        "ch06.temperature_scaled_distillation",
        "ch06.topk_bucketed_kl",
        _EXPERIMENT,
    )
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", teacher_hidden=[]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.projected_handler.calls == 0
    assert application.bucket_handler.calls == 0
    assert application.distillation_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r06_projected_submit_replays_and_exports() -> None:
    application = compose()
    run = application.coordinator.submit("session-a", _request("match"))
    assert run.state == "succeeded"
    assert run.result is not None and run.resolved_request is not None
    assert _scalar(run, "active_count") == 2
    assert _scalar(run, "denominator") == 4
    assert math.isclose(_scalar(run, "total_sse"), 2.0, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert math.isclose(_scalar(run, "mse"), 0.5, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    outputs = {item.output_id: item for item in run.result.outputs}
    indices = outputs["active_indices"].table
    assert indices is not None
    assert [row[0].value for row in indices.rows] == [0, 1]
    projected = outputs["projected"].table
    assert projected is not None and len(projected.rows) == 4
    assert [row[2].value for row in projected.rows[:2]] == [1.0, -1.0]
    assert application.projected_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("match"))
    assert replay.run_id == run.run_id
    assert replay.result == run.result
    assert application.projected_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = run.result.provenance
    assert provenance.evidence_scope == "analytical_projected_hidden_state_matching"
    assert provenance.resolved_inputs_digest == run.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [144, 152]
    assert provenance.source_refs[1].code_ids == ("Code 6.2.py",)
    text = " ".join(provenance.limitations)
    assert "C06-M04" in text and "Code 6.2.py" in text
    assert "H_S[active] @ W" in text
    assert "unshifted" in text
    assert "feature-axis" in text or "Feature-axis" in text
    assert "population" in text
    assert "Epsilon is 3" in text
    assert "active_count * d_T" in text
    assert "binary64" in text
    assert "request digest" in text
    passed = [
        check
        for check in run.result.checks
        if check.check_id == "ch06.projected_hidden_state_matching_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        run.run_id,
        "exports/session-a/projected-hidden-state-matching.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == provenance
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert exported.normalized_parameters["mask"] == [True, True, False]
    assert exported.normalized_parameters["epsilon"] == 3.0
    exported_indices = next(item for item in exported.results.outputs if item.output_id == "active_indices")
    assert exported_indices.table is not None
    assert [row[0].value for row in exported_indices.table.rows] == [0, 1]
    exported_mse = next(item for item in exported.results.outputs if item.output_id == "mse")
    assert exported_mse.scalar is not None and exported_mse.scalar.value == 0.5
    exported_total = next(item for item in exported.results.outputs if item.output_id == "total_sse")
    exported_denominator = next(item for item in exported.results.outputs if item.output_id == "denominator")
    assert exported_total.scalar is not None and exported_denominator.scalar is not None
    assert exported_mse.scalar.value == exported_total.scalar.value / exported_denominator.scalar.value
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            run.run_id,
            "exports/stolen-projected-matching.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.projected_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
