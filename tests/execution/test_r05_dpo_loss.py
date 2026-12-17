"""Packaged catalog, coordinator, replay, and export for the DPO loss."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch04.dpo_loss_diagnostic"
_PAIR = {
    "preferred_policy": [-0.5, -1.5],
    "preferred_reference": [-1.0, -2.0],
    "dispreferred_policy": [-2.0],
    "dispreferred_reference": [-1.5],
    "beta": 2.0,
}


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters = dict(_PAIR)
    parameters.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=parameters,
    )


def test_r05_dpo_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(item.experiment_id == _EXPERIMENT for item in discovered)
    assert discovered[-1].experiment_version == "0.1.0"
    chapter4 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_04")
    assert _EXPERIMENT in chapter4.experiment_ids
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", preferred_policy=[]))
    over_limit = application.coordinator.submit("session-a", _request("hot", beta=5.0))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.dpo_handler.calls == 0
    assert application.packed_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_dpo_submit_replays_and_exports_finite_margins() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("pair"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    assert outputs["preferred_policy_sum"].scalar is not None
    assert outputs["preferred_policy_sum"].scalar.value == -2.0
    assert outputs["preferred_reference_sum"].scalar is not None
    assert outputs["preferred_reference_sum"].scalar.value == -3.0
    assert outputs["dispreferred_policy_sum"].scalar is not None
    assert outputs["dispreferred_policy_sum"].scalar.value == -2.0
    assert outputs["dispreferred_reference_sum"].scalar is not None
    assert outputs["dispreferred_reference_sum"].scalar.value == -1.5
    assert outputs["preferred_relative"].scalar is not None
    assert outputs["preferred_relative"].scalar.value == 1.0
    assert outputs["dispreferred_relative"].scalar is not None
    assert outputs["dispreferred_relative"].scalar.value == -0.5
    assert outputs["delta"].scalar is not None and outputs["delta"].scalar.value == 1.5
    assert outputs["z"].scalar is not None and outputs["z"].scalar.value == 3.0
    loss = outputs["loss"].scalar
    assert loss is not None and isinstance(loss.value, float) and math.isfinite(loss.value)
    assert loss.value >= 0.0
    assert math.isclose(loss.value, math.log1p(math.exp(-3.0)), rel_tol=1e-12, abs_tol=1e-12)
    assert application.dpo_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("pair"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.dpo_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_dpo_loss"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].printed_pages.start == 107
    assert provenance.source_refs[0].printed_pages.end == 108
    assert provenance.source_refs[0].correction_ids == ("PC-108",)
    text = " ".join(provenance.limitations)
    assert "C04-M07" in text
    assert "PC-108" in text
    assert "stable softplus" in text
    assert "excluding prompt and padding" in text
    assert "without length averaging" in text
    assert "binary64" in text
    assert "Beta is 2.0." in text
    assert "request digest" in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch04.dpo_loss_diagnostic_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/dpo-loss.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.normalized_parameters["preferred_policy"] == [-0.5, -1.5]
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body

    positive = application.coordinator.submit(
        "session-a",
        _request(
            "wide",
            preferred_policy=[0.0],
            preferred_reference=[-1000.0],
            dispreferred_policy=[-1000.0],
            dispreferred_reference=[0.0],
            beta=1.0,
        ),
    )
    negative = application.coordinator.submit(
        "session-a",
        _request(
            "narrow",
            preferred_policy=[-1000.0],
            preferred_reference=[0.0],
            dispreferred_policy=[0.0],
            dispreferred_reference=[-1000.0],
            beta=1.0,
        ),
    )
    assert positive.state == "succeeded" and positive.result is not None
    assert negative.state == "succeeded" and negative.result is not None
    positive_outputs = {item.output_id: item for item in positive.result.outputs}
    negative_outputs = {item.output_id: item for item in negative.result.outputs}
    assert positive_outputs["z"].scalar is not None and positive_outputs["z"].scalar.value == 2000.0
    assert positive_outputs["loss"].scalar is not None and positive_outputs["loss"].scalar.value == 0.0
    assert negative_outputs["z"].scalar is not None and negative_outputs["z"].scalar.value == -2000.0
    assert negative_outputs["loss"].scalar is not None
    assert negative_outputs["loss"].scalar.value == 2000.0
    for label, run in (("wide", positive), ("narrow", negative)):
        exported_run = application.coordinator.export_run(
            "session-a",
            run.run_id,
            f"exports/session-a/dpo-loss-{label}.json",
        )
        exported_body = application.storage.read(exported_run.storage_key)
        assert exported_body is not None
        text_body = exported_body.decode("utf-8")
        envelope = ExportEnvelope.model_validate(json.loads(text_body))
        assert envelope.provenance == run.result.provenance
        assert "NaN" not in text_body and "Infinity" not in text_body
    assert "2000.0" in application.storage.read("exports/session-a/dpo-loss-wide.json").decode("utf-8")  # type: ignore[union-attr]
    assert "-2000.0" in application.storage.read("exports/session-a/dpo-loss-narrow.json").decode("utf-8")  # type: ignore[union-attr]
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            negative.run_id,
            "exports/stolen-dpo-loss.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.dpo_handler.calls == 3
    assert application.runtime.acquire_count == 3  # type: ignore[attr-defined]
