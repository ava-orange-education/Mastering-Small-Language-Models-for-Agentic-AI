"""Packaged catalog, coordinator, and export for both normalization variants."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch02.token_row_normalization"


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "variant": "layer_norm",
        "x": [[1, 3]],
        "gamma": [2, 3],
        "beta": [1, -1],
        "epsilon": 3,
    }
    values.update(overrides)
    if values.get("variant") == "rms_norm":
        values.pop("beta", None)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def test_r05_normalization_discovery_and_invalid_input_do_not_run() -> None:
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
    rejected = application.coordinator.submit("session-a", _request("missing-beta", beta=None))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.normalization_handler.calls == 0
    assert application.rope_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_both_variants_replay_and_export_finite_rows() -> None:
    _assert_route(
        _request("layer"),
        "layer_norm",
        "layer_variance",
        1.0,
    )
    _assert_route(
        _request("rms", variant="rms_norm", gamma=[2, 3], epsilon=4),
        "rms_norm",
        "rms_mean_square",
        5.0,
    )


def _assert_route(request: RunRequest, variant: str, statistic: str, expected: float) -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", request)
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    normalized = outputs["normalized"].table
    stats = outputs[statistic].table
    assert normalized is not None and stats is not None
    assert outputs["token_count"].scalar is not None and outputs["token_count"].scalar.value == 1
    assert outputs["model_dimension"].scalar is not None and outputs["model_dimension"].scalar.value == 2
    assert len(normalized.rows) == 2
    assert len(stats.rows) == 1
    assert stats.rows[0][1].value == expected
    assert all(isinstance(row[2].value, float) for row in normalized.rows)
    assert application.normalization_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", request)
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.normalization_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_token_row_normalization"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].printed_pages.start == 43
    assert provenance.source_refs[0].printed_pages.end == 44
    assert provenance.source_refs[1].printed_pages.start == 44
    assert provenance.source_refs[1].section_label == "C02-M06 RMSNorm derived variant"
    text = " ".join(provenance.limitations)
    assert f"Selected variant is {variant}." in text
    assert "var/(var+eps)" in text
    assert "inside the square root" in text
    assert "1e-12" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch02.normalization_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        f"exports/session-a/{variant}.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert exported.normalized_parameters["variant"] == variant
    assert "NaN" not in body and "Infinity" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            f"exports/stolen-{variant}.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.normalization_handler.calls == 1
    assert application.storage.publish_count == 1
