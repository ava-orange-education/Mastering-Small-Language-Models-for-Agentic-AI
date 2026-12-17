"""Packaged catalog, coordinator, replay, and export for symmetric granularity."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch05.symmetric_granularity_comparison"
_WEIGHTS = [[8.0, 1.0, 1.0], [1.0, -1.0, 0.0]]


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {"weights": _WEIGHTS, "bits": 3, "group_width": 2}
    parameters.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=parameters,
    )


def test_r05_symmetric_discovery_and_invalid_input_do_not_run() -> None:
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
    rejected = application.coordinator.submit("session-a", _request("empty", weights=[]))
    over_limit = application.coordinator.submit("session-a", _request("wide", group_width=5))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.symmetric_handler.calls == 0
    assert application.affine_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_symmetric_submit_replays_and_exports_codes() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("matrix"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    boundaries = outputs["scale_boundaries"].table
    assert boundaries is not None and len(boundaries.rows) == 7
    assert [row[0].value for row in boundaries.rows].count(0) == 1
    assert [row[0].value for row in boundaries.rows].count(1) == 2
    assert [row[0].value for row in boundaries.rows].count(2) == 4
    groups = [row for row in boundaries.rows if row[0].value == 2]
    assert [(row[1].value, row[2].value, row[3].value, row[4].value) for row in groups] == [
        (0, 1, 0, 2),
        (0, 1, 2, 3),
        (1, 2, 0, 2),
        (1, 2, 2, 3),
    ]
    codes = outputs["group_codes"].table
    assert codes is not None
    assert [row[2].value for row in codes.rows] == [3, 0, 3, 3, -3, 0]
    mse = outputs["group_mse"].scalar
    assert mse is not None and isinstance(mse.value, float)
    assert math.isfinite(mse.value) and mse.value >= 0.0
    assert math.isclose(mse.value, 1 / 6, rel_tol=1e-12, abs_tol=1e-12)
    assert outputs["tensor_scale_count"].scalar is not None
    assert outputs["tensor_scale_count"].scalar.value == 1
    assert outputs["channel_scale_count"].scalar is not None
    assert outputs["channel_scale_count"].scalar.value == 2
    assert outputs["group_scale_count"].scalar is not None
    assert outputs["group_scale_count"].scalar.value == 4
    assert outputs["code_limit"].scalar is not None and outputs["code_limit"].scalar.value == 3
    assert application.symmetric_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("matrix"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.symmetric_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_symmetric_granularity"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [119, 119]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [120, 120]
    text = " ".join(provenance.limitations)
    assert "C05-M02" in text
    assert "Figure 5.3" in text
    assert "derived" in text
    assert "ties to even" in text
    assert "zero-point 0" in text
    assert "binary64" in text
    assert "request digest" in text
    assert "tail" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch05.symmetric_granularity_comparison_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/symmetric-granularity.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.normalized_parameters["weights"] == _WEIGHTS
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body
    assert "-3" in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-symmetric-granularity.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.symmetric_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


def _scientific(run: object) -> dict[str, object]:
    result = run.result  # type: ignore[attr-defined]
    assert result is not None
    outputs = {item.output_id: item for item in result.outputs}
    boundaries = outputs["scale_boundaries"].table
    assert boundaries is not None

    def cells(name: str) -> list[object]:
        table = outputs[name].table
        assert table is not None
        return [row[2].value for row in table.rows]

    return {
        "bounds": [tuple(cell.value for cell in row) for row in boundaries.rows],
        "counts": tuple(
            outputs[name].scalar.value
            for name in ("tensor_scale_count", "channel_scale_count", "group_scale_count")
        ),
        "codes": tuple(cells(name) for name in ("tensor_codes", "channel_codes", "group_codes")),
        "recon": tuple(
            cells(name)
            for name in ("tensor_reconstructed", "channel_reconstructed", "group_reconstructed")
        ),
        "mse": tuple(outputs[name].scalar.value for name in ("tensor_mse", "channel_mse", "group_mse")),
        "checks": tuple((check.check_id, check.status) for check in result.checks),
    }


def test_r05_integer_weights_and_zero_matrix_export() -> None:
    application = compose()
    integers = application.coordinator.submit(
        "session-a",
        _request("integers", weights=[[8, 1, 1], [1, -1, 0]]),
    )
    floats = application.coordinator.submit("session-a", _request("floats"))
    assert integers.state == "succeeded" and floats.state == "succeeded"
    integer_science = _scientific(integers)
    float_science = _scientific(floats)
    assert integer_science["mse"] == float_science["mse"]
    assert integer_science["counts"] == float_science["counts"] == (1, 2, 4)
    assert integer_science["codes"] == float_science["codes"]
    assert integer_science["recon"] == float_science["recon"]
    assert integer_science["bounds"] == float_science["bounds"]
    assert integer_science["checks"] == (("ch05.symmetric_granularity_comparison_required_outputs", "pass"),)
    for actual, expected in zip(integer_science["mse"], (2 / 3, 1 / 3, 1 / 6), strict=True):  # type: ignore[arg-type]
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    zeros = application.coordinator.submit(
        "session-a",
        _request("zeros", weights=[[0.0, 0.0], [0.0, 0.0]], bits=8, group_width=2),
    )
    assert zeros.state == "succeeded" and zeros.result is not None
    zero_science = _scientific(zeros)
    assert zero_science["counts"] == (1, 2, 2)
    assert zero_science["mse"] == (0.0, 0.0, 0.0)
    assert zero_science["codes"] == ([0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0])
    assert zero_science["recon"] == ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    assert zero_science["checks"] == (("ch05.symmetric_granularity_comparison_required_outputs", "pass"),)
    assert application.symmetric_handler.calls == 3
    artifact = application.coordinator.export_run(
        "session-a",
        zeros.run_id,
        "exports/session-a/symmetric-zero-matrix.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.normalized_parameters["weights"] == [[0.0, 0.0], [0.0, 0.0]]
    assert "NaN" not in body and "Infinity" not in body
    assert exported.provenance == zeros.result.provenance
    integer_export = application.coordinator.export_run(
        "session-a",
        integers.run_id,
        "exports/session-a/symmetric-integer-weights.json",
    )
    integer_body = application.storage.read(integer_export.storage_key)
    assert integer_body is not None
    integer_text = integer_body.decode("utf-8")
    assert "NaN" not in integer_text and "Infinity" not in integer_text
    assert ExportEnvelope.model_validate(json.loads(integer_text)).normalized_parameters["weights"] == _WEIGHTS
    assert application.symmetric_handler.calls == 3
