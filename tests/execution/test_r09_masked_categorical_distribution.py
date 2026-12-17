"""Packaged catalog, coordinator, replay, and export for masked probabilities."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch09.masked_categorical_distribution"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "logits": [0.0, math.log(2.0), math.log(3.0)],
        "mask": [True, False, True],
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


def _column(run: object) -> list[float]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}["probabilities"].table
    assert table is not None
    return [row[0].value for row in table.rows]


def test_r09_masked_discovery_and_a_rejected_mask_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    masked = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert masked.experiment_version == "0.1.0"
    chapter9 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_09")
    assert chapter9.experiment_ids[0] == "ch09.discount_proposal_verification"
    assert chapter9.experiment_ids[1] == "ch09.dependency_gated_tasks"
    assert chapter9.experiment_ids[2] == _EXPERIMENT
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("rejected", mask=[False, False, False]),
    )
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.masked_handler.calls == 0
    assert application.gated_handler.calls == 0
    assert application.discount_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r09_masked_submit_replays_and_exports_the_admitted_distribution() -> None:
    application = compose()
    run = application.coordinator.submit("session-a", _request("fixture"))
    assert run.state == "succeeded"
    assert run.result is not None and run.resolved_request is not None
    probabilities = _column(run)
    assert probabilities[1] == 0.0
    assert math.isclose(probabilities[0], 0.25, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(probabilities[2], 0.75, rel_tol=1e-12, abs_tol=1e-12)
    outputs = {item.output_id: item for item in run.result.outputs}
    assert outputs["admitted_count"].scalar is not None
    assert outputs["admitted_count"].scalar.value == 2
    assert outputs["probability_sum"].scalar is not None
    assert math.isclose(outputs["probability_sum"].scalar.value, 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert application.masked_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("fixture"))
    assert replay.run_id == run.run_id
    assert replay.result == run.result
    assert application.masked_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = run.result.provenance
    assert provenance.evidence_scope == "masked_categorical_distribution"
    assert provenance.resolved_inputs_digest == run.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(218, 218), (223, 223), (219, 219)]
    assert provenance.source_refs[0].section_label == "Chapter 9 §3 C09-M04"
    text = " ".join(provenance.limitations)
    assert "218" in text and "223" in text and "219" in text
    assert "C09-M04" in text and "Figure 9.5" in text
    assert "caller-supplied" in text and "admitted" in text
    assert "1e-12" in text and "request digest" in text
    assert "Mask is true, false, true." in text
    passed = [
        check
        for check in run.result.checks
        if check.check_id == "ch09.masked_categorical_distribution_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    assert passed[0].expected_summary.startswith("output alignment")
    artifact = application.coordinator.export_run(
        "session-a",
        run.run_id,
        "exports/session-a/masked-categorical.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == provenance
    assert exported.results.outputs == run.result.outputs
    assert exported.normalized_parameters["mask"] == [True, False, True]
    assert exported.normalized_parameters["logits"] == list(run.resolved_request.parameters["logits"])
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert application.masked_handler.calls == 1
    with pytest.raises(ContractViolation) as blocked:
        application.coordinator.export_run(
            "session-b",
            run.run_id,
            "exports/stolen-masked-categorical.json",
        )
    assert blocked.value.code == "POLICY_DENIED"
    assert application.masked_handler.calls == 1
    assert application.gated_handler.calls == 0
    assert application.discount_handler.calls == 0
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
