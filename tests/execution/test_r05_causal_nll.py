"""Packaged catalog, coordinator, and export for causal next-token NLL."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch03.causal_nll_entropy"
_LN2 = math.log(2.0)
_LN4 = math.log(4.0)


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "tokens": [0, 2, 1],
        "logits": [[0.0, 0.0, _LN2], [_LN4, 0.0, 0.0]],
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


def test_r05_causal_nll_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert _EXPERIMENT in [item.experiment_id for item in discovered]
    chapter3 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_03")
    assert chapter3.experiment_ids[0] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("short", tokens=[0, 1], logits=[]))
    over_limit = application.coordinator.submit(
        "session-a",
        _request("over-work", tokens=[0] * 8, logits=[[0.0] * 4] * 7),
    )
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.nll_handler.calls == 0
    assert application.kv_parity_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_causal_nll_submit_replays_and_exports_the_finite_result() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("nll", mask=[True, False]))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    probabilities = outputs["probabilities"].table
    entropies = outputs["entropies"].table
    losses = outputs["active_losses"].table
    perplexity = outputs["perplexity"].table
    assert probabilities is not None and entropies is not None
    assert losses is not None and perplexity is not None
    assert len(probabilities.rows) == 6 and len(entropies.rows) == 2 and len(losses.rows) == 1
    assert losses.rows[0][0].value == 0
    assert losses.rows[0][1].value == 1
    assert losses.rows[0][2].value == 2
    assert outputs["active_count"].scalar is not None
    assert outputs["active_count"].scalar.value == 1
    assert outputs["total_nll"].scalar is not None and outputs["mean_nll"].scalar is not None
    total = outputs["total_nll"].scalar.value
    mean = outputs["mean_nll"].scalar.value
    assert isinstance(total, float) and isinstance(mean, float)
    assert math.isfinite(total) and math.isfinite(mean)
    cell = perplexity.rows[0][0]
    assert cell.state == "finite" and isinstance(cell.value, float) and math.isfinite(cell.value)
    assert application.nll_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("nll", mask=[True, False]))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.nll_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_causal_nll_entropy"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [67, 68]
    assert [ref.section_label for ref in provenance.source_refs] == [
        "C03-M01 causal next-token NLL",
        "C03-M02 predictive entropy",
    ]
    text = " ".join(provenance.limitations)
    assert "tokens[i+1]" in text
    assert "Mask is supplied." in text
    assert "nats" in text
    assert "derived" in text
    assert "IEEE-754 binary64" in text
    assert "request digest" in text
    assert "Active target count is 1." in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch03.causal_nll_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/causal-nll.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert exported.normalized_parameters["mask"] == [True, False]
    assert exported.normalized_parameters["tokens"] == [0, 2, 1]
    assert "NaN" not in body and "Infinity" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            committed.run_id,
            "exports/stolen-causal-nll.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.nll_handler.calls == 1
    assert application.storage.publish_count == 1


def test_r05_overflow_export_keeps_finite_fields_without_nonfinite_tokens() -> None:
    application = compose()
    committed = application.coordinator.submit(
        "session-a",
        _request("overflow", tokens=[0, 1], logits=[[1000.0, -1000.0]]),
    )
    assert committed.state == "succeeded" and committed.result is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    loss = outputs["active_losses"].table
    perplexity = outputs["perplexity"].table
    assert loss is not None and perplexity is not None
    assert loss.rows[0][3].value == 2000.0
    cell = perplexity.rows[0][0]
    assert cell.state == "unavailable" and cell.value is None
    assert cell.reason_code == "binary64_overflow"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/causal-nll-overflow.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.results.outputs == committed.result.outputs
    assert "NaN" not in body and "Infinity" not in body
    assert "binary64_overflow" in body
    assert application.nll_handler.calls == 1
