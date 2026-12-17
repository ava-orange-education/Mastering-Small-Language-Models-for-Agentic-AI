"""Packaged catalog, coordinator, replay, and export for population moments."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appc.population_and_weighted_moments"
_VALUES = [2, 4, 10]
_MASSES = [5000, 3000, 2000]
_EVIDENCE = (
    "2:5000;4:3000;10:2000|3|population|16/3|104/9|3.3993463423951895|"
    "distribution|21/5|229/25|3.026549190084311"
)


def _request(action_id: str, values: list[int], masses: list[int]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"values": values, "masses_bps": masses},
    )


def _ratio(run: object, output_id: str) -> tuple[int, int]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    row = table.rows[0]
    assert type(row[0].value) is int and type(row[1].value) is int
    return (row[0].value, row[1].value)


def test_ra_moments_discovery_and_a_bad_total_acquires_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    match = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert match.experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_C")
    assert appendix.experiment_ids[2] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("bad", [2, 4], [4999, 5000]),
    )
    assert rejected.state == "rejected" and rejected.result is None
    assert application.moments_handler.calls == 0
    assert application.joint_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_moments_replay_exports_reduced_summaries() -> None:
    application = compose()
    values = list(_VALUES)
    masses = list(_MASSES)
    primary = application.coordinator.submit("session-a", _request("primary", values, masses))
    assert values == _VALUES and masses == _MASSES
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _ratio(primary, "population_mean") == (16, 3)
    assert _ratio(primary, "population_variance") == (104, 9)
    assert _ratio(primary, "distribution_mean") == (21, 5)
    assert _ratio(primary, "distribution_variance") == (229, 25)
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert outputs["population_standard_deviation"].scalar.value == math.sqrt(104) / 3
    assert outputs["distribution_standard_deviation"].scalar.value == math.sqrt(229) / 5
    assert application.moments_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", [2, 4, 10], [5000, 3000, 2000]))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.moments_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "population_and_weighted_moments"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(505, 506), (505, 506)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AC-M06", "AC-M07"]
    text = " ".join(provenance.limitations)
    assert "AC-M06" in text and "AC-M07" in text and "505" in text and "506" in text
    assert "finite input caps" in text and "reduced rational" in text and "side-by-side" in text
    assert "squared input units" in text
    assert "Population mean is 16/3." in text and "Distribution variance is 229/25." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appc.population_and_weighted_moments_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/population-moments.json")
    assert _finite(exported)
    assert "16/3" in exported and "104/9" in exported and "21/5" in exported and "229/25" in exported
    assert '"state":"unavailable"' not in exported
    zero = application.coordinator.submit("session-a", _request("zero", [-2, 2], [10000, 0]))
    assert zero.state == "succeeded" and zero.result is not None
    assert _ratio(zero, "distribution_variance") == (0, 1)
    zero_spread = {item.output_id: item for item in zero.result.outputs}[
        "distribution_standard_deviation"
    ].scalar
    assert zero_spread.state == "finite" and zero_spread.value == 0.0
    zero_text = _export(application, zero.run_id, "exports/session-a/zero-moment.json")
    assert _finite(zero_text)
    assert "0/1" in zero_text and "0.0" in zero_text
    assert '"state":"unavailable"' not in zero_text
    assert application.moments_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-population-moments.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.moments_handler.calls == 2
    assert application.joint_handler.calls == 0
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
