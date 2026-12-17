"""Packaged catalog, coordinator, replay, and export for the QKV ledger."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appb.qkv_projection_shape_ledger"
_X = [[1, 2], [-1, 1], [0, 1]]
_WQ = [[1, 0], [1, 1]]
_WK = [[0, 2], [1, -1]]
_WV = [[2], [-1]]
_EVIDENCE = (
    "3x2|2x2|2x2|2x1|3x2|3x2|3x1|3x3|"
    "3,2;0,1;1,1|2,0;1,-3;1,-1|0;-3;-1|"
    "6,-3,1;0,-3,-1;2,-2,0|"
    "0:1,2=3;1:-1,1=0;2:0,1=1|"
    "0:0,2=2;1:0,1=1;2:0,1=1|"
    "0:2,-2=0;1:-2,-1=-3;2:0,-1=-1"
)


def _request(action_id: str) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={
            "inputs": _X,
            "query_weights": _WQ,
            "key_weights": _WK,
            "value_weights": _WV,
        },
    )


def _matrix(run: object, output_id: str) -> list[int]:
    result = run.result  # type: ignore[attr-defined]
    table = {item.output_id: item for item in result.outputs}[output_id].table
    return [row[-1].value for row in table.rows]


def test_ra_ledger_discovery_and_a_bad_width_acquires_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_B")
    assert appendix.experiment_ids[4] == _EXPERIMENT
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
                "inputs": _X,
                "query_weights": [[1, 0]],
                "key_weights": _WK,
                "value_weights": _WV,
            },
        ),
    )
    assert rejected.state == "rejected" and rejected.result is None
    assert application.ledger_handler.calls == 0
    assert application.projection_handler.calls == 0
    assert application.matrix_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_ledger_replay_exports_exact_scores() -> None:
    application = compose()
    inputs = [list(row) for row in _X]
    primary = application.coordinator.submit(
        "session-a",
        RunRequest(
            contract_schema_version="0.1.0",
            action_id="primary",
            experiment_id=_EXPERIMENT,
            experiment_version="0.1.0",
            mode="A",
            parameter_overrides={
                "inputs": inputs,
                "query_weights": [list(row) for row in _WQ],
                "key_weights": [list(row) for row in _WK],
                "value_weights": [list(row) for row in _WV],
            },
        ),
    )
    assert inputs == _X
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _matrix(primary, "query") == [3, 2, 0, 1, 1, 1]
    assert _matrix(primary, "scores") == [6, -3, 1, 0, -3, -1, 2, -2, 0]
    assert _matrix(primary, "value") == [0, -3, -1]
    ledger = {item.output_id: item for item in primary.result.outputs}["shape_ledger"].table
    shapes = [(row[1].value, row[2].value) for row in ledger.rows]
    assert shapes == [(3, 2), (2, 2), (2, 2), (2, 1), (3, 2), (3, 2), (3, 1), (3, 3)]
    assert application.ledger_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary"))
    assert replay.run_id == primary.run_id
    assert application.ledger_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "qkv_projection_shape_ledger"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(486, 489), (488, 488), (489, 489)]
    labels = [ref.section_label for ref in provenance.source_refs]
    assert labels == ["AB-A01", "Figure B.2", "AB-M11"]
    text = " ".join(provenance.limitations)
    assert "AB-A01" in text and "486" in text and "489" in text and "488" in text
    assert "Figure B.2" in text and "AB-M11" in text and "supplementary" in text
    assert "Shape ledger is 3x2|2x2|2x2|2x1|3x2|3x2|3x1|3x3." in text
    assert "Scores are 6,-3,1;0,-3,-1;2,-2,0." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appb.qkv_projection_shape_ledger_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/qkv-ledger.json")
    assert _finite(exported)
    assert '"state":"unavailable"' not in exported
    assert "-400000000" not in exported
    assert application.ledger_handler.calls == 1
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-qkv-ledger.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.ledger_handler.calls == 1
    assert application.projection_handler.calls == 0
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
