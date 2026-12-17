"""Packaged catalog, coordinator, replay, and export for information measures."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appc.categorical_information_measures"
_IDS = [11, 3, 7]
_P = [10000, 0, 0]
_Q = [8000, 1500, 500]
_EVIDENCE = (
    "11:10000:8000;3:0:1500;7:0:500|11|0.0|0.6128694524619495|"
    "0.2231435513142097|0.22314355131420976|+inf:zero_p_support:3,7|0.2231435513142097"
)


def _request(action_id: str, p_masses: list[int], q_masses: list[int]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "vocabulary_ids": _IDS,
            "p_masses_bps": p_masses,
            "q_masses_bps": q_masses,
            "target_id": 11,
        },
    )


def _cell(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    return {item.output_id: item for item in result.outputs}[output_id].table.rows[0][0]


def test_ra_information_discovery_and_a_bad_total_acquires_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    match = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert match.experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_C")
    assert appendix.experiment_ids[3] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", [9999, 0, 0], _Q))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.information_handler.calls == 0
    assert application.moments_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_information_replay_exports_infinity_and_finite_zero() -> None:
    application = compose()
    identifiers = list(_IDS)
    p_masses = list(_P)
    q_masses = list(_Q)
    primary = application.coordinator.submit(
        "session-a",
        RunRequest(
            contract_schema_version="0.1.0",
            action_id="primary",
            experiment_id=_EXPERIMENT,
            experiment_version="0.1.0",
            mode="A",
            parameter_overrides={
                "vocabulary_ids": identifiers,
                "p_masses_bps": p_masses,
                "q_masses_bps": q_masses,
                "target_id": 11,
            },
        ),
    )
    assert identifiers == _IDS and p_masses == _P and q_masses == _Q
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    entropy = _cell(primary, "entropy_p")
    cross = _cell(primary, "cross_entropy")
    forward = _cell(primary, "forward_kl")
    reverse = _cell(primary, "reverse_kl")
    nll = _cell(primary, "target_nll")
    assert entropy.state == "finite" and entropy.value == 0.0
    assert cross.state == "finite" and math.isclose(cross.value, 0.2231435513142097, rel_tol=1e-12, abs_tol=1e-12)
    assert nll.state == "finite" and math.isclose(nll.value, 0.2231435513142097, rel_tol=1e-12, abs_tol=1e-12)
    assert forward.state == "finite" and math.isclose(
        cross.value,
        entropy.value + forward.value,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert reverse.state == "positive_infinity" and reverse.value is None
    assert reverse.reason_code == "zero_p_support:3,7"
    assert application.information_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", [10000, 0, 0], [8000, 1500, 500]))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.information_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "categorical_information_measures"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(506, 507), (507, 510), (508, 508), (510, 510)]
    labels = [ref.section_label for ref in provenance.source_refs]
    assert labels == ["AC-M08", "AC-M09-AC-M11", "Figure C.4", "Figure C.5"]
    text = " ".join(provenance.limitations)
    assert "AC-M08" in text and "AC-M11" in text and "506" in text and "510" in text
    assert "Figure C.4" in text and "Figure C.5" in text
    assert "positive-infinity" in text and "reporting order" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appc.categorical_information_measures_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/information-measures.json")
    assert _finite(exported)
    assert '"state":"positive_infinity"' in exported and '"value":null' in exported
    assert "zero_p_support:3,7" in exported and "0.0" in exported
    assert '"state":"finite"' in exported
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-information-measures.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.information_handler.calls == 1
    assert application.moments_handler.calls == 0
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
