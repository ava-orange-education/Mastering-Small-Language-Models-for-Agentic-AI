"""Packaged catalog, coordinator, and export for the pre-norm transformer cell."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch02.pre_norm_transformer_cell"
_IDENTITY = [[1, 0], [0, 1]]


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "x": [[1, -1], [-1, 1]],
        "ln1_gamma": [2, 2],
        "ln1_beta": [0, 0],
        "ln1_epsilon": 3,
        "ln2_gamma": [1, 1],
        "ln2_beta": [0, 0],
        "ln2_epsilon": 3,
        "w_q": _IDENTITY,
        "w_k": _IDENTITY,
        "w_v": _IDENTITY,
        "w_o": _IDENTITY,
        "w1": _IDENTITY,
        "b1": [0, 0],
        "w2": _IDENTITY,
        "b2": [0, 0],
        "rope": True,
    }
    values.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def _over_limit() -> dict[str, object]:
    def filled(rows: int, cols: int) -> list[list[float]]:
        return [[1.0] * cols for _row in range(rows)]

    return {
        "x": filled(3, 1),
        "ln1_gamma": [1.0],
        "ln1_beta": [0.0],
        "ln2_gamma": [1.0],
        "ln2_beta": [0.0],
        "w_q": filled(2, 1),
        "w_k": filled(2, 1),
        "w_v": filled(2, 3),
        "w_o": filled(6, 1),
        "w1": filled(1, 2),
        "b1": [0.0, 0.0],
        "w2": filled(2, 1),
        "b2": [0.0],
        "rope": False,
    }


def test_r05_cell_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert _EXPERIMENT in [item.experiment_id for item in discovered]
    chapter2 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_02")
    assert _EXPERIMENT in chapter2.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("ragged", x=[[1, -1], [1]]))
    over_limit = application.coordinator.submit("session-a", _request("over-limit", **_over_limit()))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.cell_handler.calls == 0
    assert application.ffn_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_cell_submit_replays_and_exports_the_stage_outputs() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("cell"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    permissions = outputs["causal_permissions"].table
    weights = outputs["head_weights"].table
    residual = outputs["attention_residual"].table
    assert permissions is not None and weights is not None and residual is not None
    assert [row[3].value for row in permissions.rows] == [1, 0, 1, 1]
    assert all(type(row[3].value) is int for row in permissions.rows)
    assert weights.rows[1][3].value == 0.0
    assert all(isinstance(row[3].value, float) for row in weights.rows)
    assert [row[2].value for row in residual.rows] == [2.0, -2.0, pytest.approx(-1.7965706955055518), pytest.approx(1.7965706955055518)]
    assert application.cell_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("cell"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.cell_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_pre_norm_transformer_cell"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].printed_pages.start == 48
    assert provenance.source_refs[0].printed_pages.end == 49
    assert provenance.source_refs[0].correction_ids == ("PC-048", "PC-049")
    text = " ".join(provenance.limitations)
    assert "RoPE is enabled." in text
    assert "1e-12" in text
    assert "LayerNorm" in text and "residual" in text
    passed = [check for check in committed.result.checks if check.check_id == "ch02.pre_norm_cell_required_outputs"]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/pre-norm-cell.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert "-2" in body or "-2.0" in body
    assert "NaN" not in body and "Infinity" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-cell.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.cell_handler.calls == 1
    assert application.storage.publish_count == 1
