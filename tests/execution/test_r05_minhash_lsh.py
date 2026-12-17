"""Packaged catalog, coordinator, replay, and export for MinHash and LSH."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch04.minhash_lsh_comparison"
_A = "The quick brown fox jumps"
_B = "The quick brown fox jumps over"


def _request(
    action_id: str,
    *,
    documents: list[str] | None = None,
    band_count: int = 32,
    threshold: float = 0.75,
) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "documents": [_A, _B] if documents is None else documents,
            "shingle_width": 3,
            "signature_length": 128,
            "band_count": band_count,
            "threshold": threshold,
        },
    )


def test_r05_minhash_discovery_and_invalid_input_do_not_run() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[0].experiment_id == "ch01.kv_cache_estimator"
    assert discovered[0].limits.max_parameter_product == 8_000_000
    minhash = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert minhash.experiment_version == "0.1.0"
    chapter4 = next(unit for unit in application.catalog.units if unit.unit_id == "Chapter_04")
    assert _EXPERIMENT in chapter4.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("surrogate", documents=["\ud800"]))
    over_limit = application.coordinator.submit("session-a", _request("long", documents=["a"] * 9))
    assert rejected.state == "rejected" and over_limit.state == "rejected"
    assert rejected.result is None and over_limit.result is None
    assert application.minhash_handler.calls == 0
    assert application.utf8_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r05_minhash_submit_replays_and_exports_defined_and_undefined_ratios() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("pair"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    outputs = {item.output_id: item for item in committed.result.outputs}
    pairs = outputs["pair_comparisons"].table
    assert pairs is not None and len(pairs.rows) == 1
    row = pairs.rows[0]
    assert (row[0].value, row[1].value) == (0, 1)
    assert (row[2].value, row[3].value, row[4].value) == (3, 4, 0.75)
    assert row[5].value == 84 and row[6].value == 0.65625
    assert (row[7].value, row[8].value, row[9].value) == (1, 1, 1)
    assert outputs["true_positive"].scalar is not None and outputs["true_positive"].scalar.value == 1
    assert outputs["false_positive"].scalar is not None and outputs["false_positive"].scalar.value == 0
    assert outputs["false_negative"].scalar is not None and outputs["false_negative"].scalar.value == 0
    precision = outputs["precision"].table
    recall = outputs["recall"].table
    assert precision is not None and recall is not None
    assert precision.rows[0][0].state == "finite" and precision.rows[0][0].value == 1.0
    assert recall.rows[0][0].state == "finite" and recall.rows[0][0].value == 1.0
    assert application.minhash_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("pair"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.minhash_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "deterministic_minhash_lsh_comparison"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert [ref.printed_pages.start for ref in provenance.source_refs] == [93, 93]
    assert [ref.printed_pages.end for ref in provenance.source_refs] == [95, 95]
    assert provenance.source_refs[1].code_ids == ("Code 4.3.py",)
    text = " ".join(provenance.limitations)
    assert "adaptation" in text
    assert "BLAKE2b" in text
    assert "Random(42)" in text
    assert "band count is 32" in text
    assert "Inclusive threshold is 0.75" in text
    assert "request digest" in text
    assert "Document count is 2." in text
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch04.minhash_lsh_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/minhash-lsh.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.normalized_parameters["documents"] == [_A, _B]
    assert exported.provenance == provenance
    assert "NaN" not in body and "Infinity" not in body
    assert application.minhash_handler.calls == 1

    missed = application.coordinator.submit("session-a", _request("miss", band_count=1))
    assert missed.state == "succeeded" and missed.result is not None
    missed_outputs = {item.output_id: item for item in missed.result.outputs}
    missed_pairs = missed_outputs["pair_comparisons"].table
    missed_precision = missed_outputs["precision"].table
    missed_recall = missed_outputs["recall"].table
    assert missed_pairs is not None and missed_precision is not None and missed_recall is not None
    assert (missed_pairs.rows[0][7].value, missed_pairs.rows[0][8].value, missed_pairs.rows[0][9].value) == (1, 0, 0)
    assert missed_outputs["false_negative"].scalar is not None
    assert missed_outputs["false_negative"].scalar.value == 1
    assert missed_precision.rows[0][0].value is None
    assert missed_precision.rows[0][0].reason_code == "zero_predicted_positive_count"
    assert missed_recall.rows[0][0].state == "finite" and missed_recall.rows[0][0].value == 0.0
    missed_artifact = application.coordinator.export_run(
        "session-a",
        missed.run_id,
        "exports/session-a/minhash-lsh-miss.json",
    )
    missed_body = application.storage.read(missed_artifact.storage_key)
    assert missed_body is not None
    missed_text = missed_body.decode("utf-8")
    missed_export = ExportEnvelope.model_validate(json.loads(missed_text))
    assert missed_export.provenance == missed.result.provenance
    assert "zero_predicted_positive_count" in missed_text
    assert '"value":null' in missed_text or '"value": null' in missed_text
    assert "NaN" not in missed_text and "Infinity" not in missed_text
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            missed.run_id,
            "exports/stolen-minhash-lsh.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.minhash_handler.calls == 2
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]
