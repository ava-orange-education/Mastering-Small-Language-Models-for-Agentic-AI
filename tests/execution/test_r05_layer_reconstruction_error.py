"""Packaged catalog, coordinator, replay, and export for reconstruction error."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch05.layer_reconstruction_error"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "weights": [[1.0], [1.0]],
        "candidate_a": [[0.75], [1.0]],
        "candidate_b": [[1.0], [0.5]],
        "calibration": [[4.0, 0.0], [0.0, 1.0]],
        "held_out": [[0.0, 4.0], [1.0, 0.0]],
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


def _value(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    assert result is not None
    outputs = {item.output_id: item for item in result.outputs}
    scalar = outputs[output_id].scalar
    assert scalar is not None
    return scalar.value


def test_r05_layer_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    match = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert match.experiment_version == "0.1.0"
    chapter5 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_05")
    assert _EXPERIMENT in chapter5.experiment_ids
    assert "ch05.grouped_quantization_storage" in chapter5.experiment_ids
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", weights=[]))
    mismatch = application.coordinator.submit("session-a", _request("shape", candidate_a=[[1.0]]))
    assert rejected.state == "rejected" and mismatch.state == "rejected"
    assert rejected.result is None and mismatch.result is None
    assert application.layer_handler.calls == 0
    assert application.grouped_storage_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_layer_submit_replays_and_exports_errors() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("compare"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    assert math.isclose(_value(committed, "a_weight_mse"), 1 / 32, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert math.isclose(_value(committed, "b_weight_mse"), 1 / 8, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert _value(committed, "a_calibration_direct") == _value(committed, "a_calibration_trace") == 1.0
    assert _value(committed, "b_held_out_direct") == _value(committed, "b_held_out_trace") == 4.0
    assert _value(committed, "a_calibration_agreement") == 1
    assert _value(committed, "b_held_out_agreement") == 1
    assert _value(committed, "n_cal") == 2 and _value(committed, "n_hold") == 2
    assert application.layer_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("compare"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.layer_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "analytical_layer_reconstruction_error"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [122, 122]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [124, 124]
    text = " ".join(provenance.limitations)
    assert "C05-M04" in text and "Figure 5.4" in text
    assert "derived" in text
    assert "Y = X @ W" in text
    assert "Calibration and held-out" in text
    assert "binary64" in text
    assert "request digest" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch05.layer_reconstruction_error_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/layer-reconstruction-error.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-layer-reconstruction.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.layer_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
