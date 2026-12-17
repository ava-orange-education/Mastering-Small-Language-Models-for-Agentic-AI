"""Packaged catalog, coordinator, replay, and export for latency summaries."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch05.supplied_latency_summary"
_FIXTURE = [
    0.100,
    0.019,
    0.018,
    0.017,
    0.016,
    0.015,
    0.014,
    0.013,
    0.012,
    0.011,
    0.010,
    0.009,
    0.008,
    0.007,
    0.006,
    0.005,
    0.004,
    0.003,
    0.002,
    0.001,
]


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {"samples": _FIXTURE}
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


def test_r05_latency_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    match = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert match.experiment_version == "0.1.0"
    chapter5 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_05")
    assert chapter5.experiment_ids[-1] == _EXPERIMENT
    assert "ch05.layer_reconstruction_error" in chapter5.experiment_ids
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", samples=[]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.supplied_latency_handler.calls == 0
    assert application.layer_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_latency_submit_replays_and_exports_samples() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("summary"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    assert _value(committed, "sample_count") == 20
    assert _value(committed, "p95_rank") == 19
    assert math.isclose(_value(committed, "mean"), 0.0145, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert math.isclose(_value(committed, "median"), 0.0105, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    assert math.isclose(_value(committed, "p95"), 0.019, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    samples = next(item for item in committed.result.outputs if item.output_id == "samples")
    assert samples.table is not None
    durations = [row[1].value for row in samples.table.rows]
    assert durations[0] == _FIXTURE[0]
    assert durations == _FIXTURE
    assert application.supplied_latency_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("summary"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.supplied_latency_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "analytical_supplied_latency_summary"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [129, 129]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [130, 130]
    text = " ".join(provenance.limitations)
    assert "C05-W02" in text and "Code 5.2.py" in text
    assert "seconds per call" in text
    assert "binary64" in text
    assert "Nearest-rank" in text
    assert "caller-supplied" in text
    assert "request digest" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch05.supplied_latency_summary_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/supplied-latency-summary.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body
    exported_samples = next(item for item in exported.results.outputs if item.output_id == "samples")
    assert exported_samples.table is not None
    exported_durations = [row[1].value for row in exported_samples.table.rows]
    assert exported_durations[0] == 0.1
    assert exported_durations == _FIXTURE
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-supplied-latency.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.supplied_latency_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
