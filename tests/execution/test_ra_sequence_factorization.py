"""Packaged catalog, coordinator, replay, and export for sequence factorization."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appc.autoregressive_sequence_factorization"
_VOCAB = [11, 3]
_OBSERVED = [11, 3, 11]
_ROWS = [[0, 10000], [2500, 7500], [5000, 5000]]
_MASK = [False, True, True]


def _request(action_id: str) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "vocabulary_ids": _VOCAB,
            "observed_ids": _OBSERVED,
            "conditional_masses_bps": _ROWS,
            "score_mask": _MASK,
        },
    )


def test_ra_factorization_discovery_and_bad_row_acquires_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert discovered[-1].experiment_id == _EXPERIMENT
    assert discovered[-1].experiment_version == "0.1.0"
    assert len(discovered) == 103
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_C")
    assert appendix.experiment_ids[-1] == _EXPERIMENT
    assert len(appendix.experiment_ids) == 6
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        RunRequest(
            contract_schema_version="0.1.0",
            action_id="bad",
            experiment_id=_EXPERIMENT,
            experiment_version="0.1.0",
            mode="A",
            parameter_overrides={
                "vocabulary_ids": _VOCAB,
                "observed_ids": _OBSERVED,
                "conditional_masses_bps": [[8000, 2000], [2500, 7400], [5000, 5000]],
                "score_mask": [True, False, True],
            },
        ),
    )
    assert rejected.state == "rejected" and rejected.result is None
    assert application.factorization_handler.calls == 0
    assert application.softmax_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_factorization_replay_exports_fractions_and_tagged_logs() -> None:
    application = compose()
    vocabulary = list(_VOCAB)
    observed = list(_OBSERVED)
    rows = [list(row) for row in _ROWS]
    mask = list(_MASK)
    primary = application.coordinator.submit(
        "session-a",
        RunRequest(
            contract_schema_version="0.1.0",
            action_id="primary",
            experiment_id=_EXPERIMENT,
            experiment_version="0.1.0",
            mode="A",
            parameter_overrides={
                "vocabulary_ids": vocabulary,
                "observed_ids": observed,
                "conditional_masses_bps": rows,
                "score_mask": mask,
            },
        ),
    )
    assert vocabulary == _VOCAB and observed == _OBSERVED and rows == _ROWS and mask == _MASK
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    outputs = {item.output_id: item for item in primary.result.outputs}
    full = tuple(cell.value for cell in outputs["full_probability"].table.rows[0])
    scored = tuple(cell.value for cell in outputs["scored_probability"].table.rows[0])
    assert full == (0, 1) and scored == (3, 8)
    assert outputs["scored_count"].scalar.value == 2
    full_log = outputs["full_log_probability"].table.rows[0][0]
    assert full_log.state == "negative_infinity" and full_log.value is None
    assert full_log.reason_code == "zero_factor:0"
    assert outputs["total_nll"].table.rows[0][0].state == "finite"
    assert application.factorization_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.factorization_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "autoregressive_sequence_factorization"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(512, 514)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AC-M15-AC-M16"]
    text = " ".join(provenance.limitations)
    assert "AC-M15" in text and "AC-M16" in text and "512" in text and "514" in text
    assert "basis-point" in text and "empty initial prefix" in text and "explicit score masking" in text
    assert "Full probability is 0/1." in text and "Scored probability is 3/8." in text
    assert "Full log state is zero_factor:0." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appc.autoregressive_sequence_factorization_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert "empty:11:0:0" in passed[0].evidence_reference
    assert "3/8" in passed[0].evidence_reference
    exported = _export(application, primary.run_id, "exports/session-a/sequence-factorization.json")
    assert _finite(exported)
    assert "0/1" in exported and "3/8" in exported
    assert '"state":"negative_infinity"' in exported
    assert "Infinity" not in exported and "NaN" not in exported
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-sequence-factorization.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.factorization_handler.calls == 1
    assert application.softmax_handler.calls == 0
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]


def _export(application: object, run_id: str, key: str) -> str:
    artifact = application.coordinator.export_run("session-a", run_id, key)  # type: ignore[attr-defined]
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(text))
    assert exported.provenance is not None
    return text


def _finite(text: str) -> bool:
    def walk(value: object) -> bool:
        if isinstance(value, float):
            return math.isfinite(value)
        if isinstance(value, dict):
            return all(walk(item) for item in value.values())
        if isinstance(value, list):
            return all(walk(item) for item in value)
        return True

    return walk(json.loads(text))
