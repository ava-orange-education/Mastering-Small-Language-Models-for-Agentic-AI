"""Packaged catalog, coordinator, and export for tied-readout superposition."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch03.feature_superposition"
_D = [[1.0, 0.0, 3.0 / 5.0], [0.0, 1.0, -4.0 / 5.0]]


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "dictionary": _D,
        "activities": [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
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


def test_r05_superposition_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert _EXPERIMENT in [item.experiment_id for item in discovered]
    chapter3 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_03")
    assert _EXPERIMENT in chapter3.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("zero-column", dictionary=[[1.0, 0.0], [0.0, 0.0]], activities=[[0.0, 1.0]]),
    )
    over_limit = application.coordinator.submit(
        "session-a",
        _request(
            "over-work",
            dictionary=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            activities=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        ),
    )
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.feature_handler.calls == 0
    assert application.nll_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_superposition_submit_replays_and_exports_the_finite_result() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("superposition"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    gram = outputs["gram"].table
    readouts = outputs["readouts"].table
    errors = outputs["signed_errors"].table
    mse = outputs["mse"].table
    assert gram is not None and readouts is not None and errors is not None and mse is not None
    assert len(gram.rows) == 9 and len(readouts.rows) == 6 and len(errors.rows) == 6
    assert len(mse.rows) == 2
    assert all(
        isinstance(row[2].value, float) and math.isfinite(row[2].value)
        for row in (*gram.rows, *readouts.rows, *errors.rows)
    )
    assert outputs["feature_count"].scalar is not None
    assert outputs["feature_count"].scalar.value == 3
    assert outputs["case_count"].scalar is not None
    assert outputs["case_count"].scalar.value == 2
    assert application.feature_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("superposition"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.feature_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_feature_superposition"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [70, 78]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [72, 78]
    text = " ".join(provenance.limitations)
    assert "Tied readout is D.T @ (D @ s)." in text
    assert "supplementary synthetic mathematics" in text
    assert "1e-12" in text
    assert "rank(G) <= d" in text
    assert "request digest" in text
    assert "Case count is 2." in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch03.feature_superposition_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/feature-superposition.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert "NaN" not in body and "Infinity" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-feature-superposition.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.feature_handler.calls == 1
    assert application.storage.publish_count == 1
