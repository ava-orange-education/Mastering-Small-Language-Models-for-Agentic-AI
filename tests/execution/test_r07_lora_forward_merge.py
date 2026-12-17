"""Packaged catalog, coordinator, replay, and export for LoRA equivalence."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch07.lora_forward_merge_equivalence"


def _request(action_id: str, **overrides: object) -> RunRequest:
    parameters: dict[str, object] = {
        "w0": [[1, 0, 2], [0, -1, 1]],
        "factor_a": [[1, 2, 0], [0, 1, -1]],
        "factor_b": [[2, 0], [-1, 1]],
        "inputs": [[1, 2, -1], [0, 1, 1]],
        "alpha": 3,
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


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    assert result is not None
    outputs = {item.output_id: item for item in result.outputs}
    scalar = outputs[output_id].scalar
    assert scalar is not None
    return scalar.value


def test_r07_lora_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    assert any(
        item.experiment_id == _EXPERIMENT and item.experiment_version == "0.1.0"
        for item in discovered
    )
    chapter7 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_07")
    assert chapter7.experiment_ids[0] == _EXPERIMENT
    assert len(application.catalog.units) == 21
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("empty", w0=[]))
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.lora_handler.calls == 0
    assert application.projected_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r07_lora_submit_replays_and_exports() -> None:
    application = compose()
    run = application.coordinator.submit("session-a", _request("merge"))
    assert run.state == "succeeded"
    assert run.result is not None and run.resolved_request is not None
    assert _scalar(run, "rank") == 2
    assert _scalar(run, "dense_count") == 6
    assert _scalar(run, "adapter_count") == 10
    assert math.isclose(_scalar(run, "scale"), 1.5, rel_tol=1e-12, abs_tol=1e-12)  # type: ignore[arg-type]
    outputs = {item.output_id: item for item in run.result.outputs}
    unmerged = outputs["y_unmerged"].table
    merged = outputs["y_merged"].table
    assert unmerged is not None and merged is not None
    assert [row[2].value for row in unmerged.rows] == [row[2].value for row in merged.rows]
    assert application.lora_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("merge"))
    assert replay.run_id == run.run_id
    assert replay.result == run.result
    assert application.lora_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = run.result.provenance
    assert provenance.evidence_scope == "analytical_lora_forward_merge_equivalence"
    assert provenance.resolved_inputs_digest == run.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(165, 166), (168, 173)]
    text = " ".join(provenance.limitations)
    assert "C07-M01" in text and "165" in text and "166" in text
    assert "C07-M02" in text and "168" in text and "173" in text
    assert "alpha/r" in text
    assert "[r, d_in]" in text and "[d_out, r]" in text
    assert "bias-free" in text
    assert "row batches" in text or "Row batches" in text
    assert "binary64" in text
    assert "request digest" in text
    assert "Alpha is 3" in text
    passed = [
        check
        for check in run.result.checks
        if check.check_id == "ch07.lora_forward_merge_equivalence_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        run.run_id,
        "exports/session-a/lora-forward-merge.json",
    )
    body = application.storage.read(artifact.storage_key)
    assert body is not None
    exported_text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(exported_text))
    assert exported.provenance == provenance
    assert "NaN" not in exported_text and "Infinity" not in exported_text
    assert exported.normalized_parameters["alpha"] == 3.0
    exported_dense = next(item for item in exported.results.outputs if item.output_id == "dense_count")
    exported_adapter = next(item for item in exported.results.outputs if item.output_id == "adapter_count")
    assert exported_dense.scalar is not None and exported_dense.scalar.value == 6
    assert exported_adapter.scalar is not None and exported_adapter.scalar.value == 10
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            run.run_id,
            "exports/stolen-lora.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.lora_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
