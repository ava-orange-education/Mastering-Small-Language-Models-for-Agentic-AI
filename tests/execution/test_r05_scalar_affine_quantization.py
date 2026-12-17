"""Packaged catalog, coordinator, replay, and export for affine quantization."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch05.scalar_affine_quantization"
_VALUES = [-2.0, -1.0, -0.75, 0.0, 0.70, 2.60, 4.0]


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "values": _VALUES,
        "scale": 0.5,
        "qmin": 0,
        "qmax": 7,
        "zero_point": 2,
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


def test_r05_affine_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    match = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert match.experiment_version == "0.1.0"
    chapter5 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_05")
    assert _EXPERIMENT in chapter5.experiment_ids
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", values=[]))
    over_limit = application.coordinator.submit("session-a", _request("wide", qmax=17))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.affine_handler.calls == 0
    assert application.dpo_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_affine_submit_replays_and_exports_codes() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("vector"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    table = outputs["quantized"].table
    assert table is not None and len(table.rows) == 7
    assert [row[0].value for row in table.rows] == [-2, 0, 0, 2, 3, 7, 10]
    assert [row[1].value for row in table.rows] == [0, 0, 0, 2, 3, 7, 7]
    assert [row[4].value for row in table.rows] == [1, 0, 0, 0, 0, 1, 1]
    assert [row[5].value for row in table.rows] == [1, 0, 0, 0, 0, 0, 1]
    assert [row[6].value for row in table.rows] == [1, 1, 1, 0, 0, 1, 1]
    assert table.rows[5][4].value == 1 and table.rows[5][5].value == 0
    assert outputs["x_min"].scalar is not None and outputs["x_min"].scalar.value == -1.0
    assert outputs["x_max"].scalar is not None and outputs["x_max"].scalar.value == 2.5
    mse = outputs["mse"].scalar
    assert mse is not None and isinstance(mse.value, float)
    assert math.isfinite(mse.value) and mse.value >= 0.0
    assert math.isclose(mse.value, 269 / 560, rel_tol=1e-12, abs_tol=1e-12)
    assert outputs["outside_count"].scalar is not None and outputs["outside_count"].scalar.value == 3
    assert outputs["clipped_count"].scalar is not None and outputs["clipped_count"].scalar.value == 2
    assert outputs["endpoint_count"].scalar is not None and outputs["endpoint_count"].scalar.value == 5
    assert application.affine_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("vector"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.affine_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_scalar_affine_quantization"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [117, 117]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [118, 118]
    text = " ".join(provenance.limitations)
    assert "C05-M01" in text
    assert "Figure 5.2" in text
    assert "ties to even" in text
    assert "before the zero-point" in text
    assert "independent" in text
    assert "binary64" in text
    assert "request digest" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch05.scalar_affine_quantization_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/scalar-affine-quantization.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.normalized_parameters["values"] == _VALUES
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body
    assert "-2" in body and "10" in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-affine-quantization.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.affine_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
