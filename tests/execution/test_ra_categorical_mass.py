"""Packaged catalog, coordinator, replay, and export for categorical mass."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appc.categorical_distribution_and_event_mass"
_EVIDENCE = (
    "11:8000/10000;3:1500/10000;7:500/10000|3|1500/10000|"
    "11,7|8500/10000|3|1500/10000"
)


def _request(action_id: str, event: list[int]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "vocabulary_ids": [11, 3, 7],
            "masses_bps": [8000, 1500, 500],
            "target_id": 3,
            "event_ids": event,
        },
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite" and type(scalar.value) is int
    return scalar


def test_ra_categorical_discovery_and_a_bad_total_acquires_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    match = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert match.experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_C")
    assert appendix.experiment_ids[0] == _EXPERIMENT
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
                "vocabulary_ids": [11, 3, 7],
                "masses_bps": [7999, 1500, 500],
                "target_id": 3,
                "event_ids": [7],
            },
        ),
    )
    assert rejected.state == "rejected" and rejected.result is None
    assert application.categorical_handler.calls == 0
    assert application.ledger_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_categorical_replay_exports_basis_points() -> None:
    application = compose()
    identifiers = [11, 3, 7]
    masses = [8000, 1500, 500]
    event = [7, 11]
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
                "masses_bps": masses,
                "target_id": 3,
                "event_ids": event,
            },
        ),
    )
    assert identifiers == [11, 3, 7] and masses == [8000, 1500, 500] and event == [7, 11]
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "target_mass_bps").value == 1500
    assert _scalar(primary, "event_mass_bps").value == 8500
    assert _scalar(primary, "complement_mass_bps").value == 1500
    distribution = {item.output_id: item for item in primary.result.outputs}["distribution"].table
    assert [row[4].value for row in distribution.rows] == [10000, 10000, 10000]
    assert application.categorical_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", [7, 11]))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.categorical_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "categorical_distribution_and_event_mass"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(500, 502), (502, 502)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AC-M02", "Figure C.1"]
    text = " ".join(provenance.limitations)
    assert "AC-M02" in text and "500" in text and "502" in text and "Figure C.1" in text
    assert "basis-point" in text and "supplementary" in text
    assert "Target mass is 1500/10000." in text
    assert "Event mass is 8500/10000." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appc.categorical_distribution_and_event_mass_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/categorical-mass.json")
    assert _finite(exported)
    assert "1500/10000" in exported and "8500/10000" in exported
    assert '"state":"unavailable"' not in exported
    empty = application.coordinator.submit("session-a", _request("empty", []))
    empty_mass = _scalar(empty, "event_mass_bps")
    assert empty_mass.value == 0 and empty_mass.state == "finite"
    empty_text = _export(application, empty.run_id, "exports/session-a/empty-event.json")
    assert "0/10000" in empty_text and '"state":"unavailable"' not in empty_text
    assert application.categorical_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-categorical-mass.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.categorical_handler.calls == 2
    assert application.ledger_handler.calls == 0
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]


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
