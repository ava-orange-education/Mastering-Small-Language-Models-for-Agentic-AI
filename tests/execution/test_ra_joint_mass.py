"""Packaged catalog, coordinator, replay, and export for joint mass."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appc.joint_marginal_and_conditional_mass"
_X = [11, 3, 7, 5]
_Y = [4, 9, 2]
_JOINT = [[1500, 500, 0], [1000, 2500, 0], [0, 0, 0], [500, 1000, 3000]]
_EVIDENCE = (
    "11,4:1500;11,9:500;11,2:0;3,4:1000;3,9:2500;3,2:0;"
    "7,4:0;7,9:0;7,2:0;5,4:500;5,9:1000;5,2:3000|"
    "11:2000;3:3500;7:0;5:4500|4:3000;9:4000;2:3000|"
    "11:3/4,1/4,0/1;3:2/7,5/7,0/1;7:zero_x_marginal;5:1/9,2/9,2/3"
)


def _request(action_id: str) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"x_ids": _X, "y_ids": _Y, "joint_masses_bps": _JOINT},
    )


def test_ra_joint_discovery_and_a_bad_total_acquires_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    match = next(item for item in discovered if item.experiment_id == _EXPERIMENT)
    assert match.experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_C")
    assert appendix.experiment_ids[1] == _EXPERIMENT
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
                "x_ids": _X,
                "y_ids": _Y,
                "joint_masses_bps": [[1499, 500, 0], [1000, 2500, 0], [0, 0, 0], [500, 1000, 3000]],
            },
        ),
    )
    assert rejected.state == "rejected" and rejected.result is None
    assert application.joint_handler.calls == 0
    assert application.categorical_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_joint_replay_exports_reduced_rows() -> None:
    application = compose()
    x_ids = list(_X)
    y_ids = list(_Y)
    joint = [list(row) for row in _JOINT]
    primary = application.coordinator.submit(
        "session-a",
        RunRequest(
            contract_schema_version="0.1.0",
            action_id="primary",
            experiment_id=_EXPERIMENT,
            experiment_version="0.1.0",
            mode="A",
            parameter_overrides={"x_ids": x_ids, "y_ids": y_ids, "joint_masses_bps": joint},
        ),
    )
    assert x_ids == _X and y_ids == _Y and joint == _JOINT
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert [row[2].value for row in outputs["x_marginals"].table.rows] == [2000, 3500, 0, 4500]
    assert [row[2].value for row in outputs["y_marginals"].table.rows] == [3000, 4000, 3000]
    unavailable = outputs["conditional_rows"].table.rows[2][2]
    assert unavailable.state == "unavailable" and unavailable.reason_code == "zero_x_marginal"
    terms = outputs["conditional_terms"].table.rows
    assert (terms[0][4].value, terms[0][5].value) == (3, 4)
    assert (terms[3][4].value, terms[3][5].value) == (2, 7)
    assert (terms[8][4].value, terms[8][5].value) == (2, 3)
    assert application.joint_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.joint_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "joint_marginal_and_conditional_mass"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(502, 505), (502, 505)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AC-M03", "AC-M05"]
    text = " ".join(provenance.limitations)
    assert "AC-M03" in text and "AC-M05" in text and "502" in text and "505" in text
    assert "basis-point" in text and "exact rational" in text and "zero-marginal" in text
    assert "3/4" in text and "zero_x_marginal" in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appc.joint_marginal_and_conditional_mass_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/joint-mass.json")
    assert _finite(exported)
    assert "3/4" in exported and "2/7" in exported and "2/3" in exported
    assert "zero_x_marginal" in exported and '"state":"unavailable"' in exported
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-joint-mass.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.joint_handler.calls == 1
    assert application.categorical_handler.calls == 0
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
