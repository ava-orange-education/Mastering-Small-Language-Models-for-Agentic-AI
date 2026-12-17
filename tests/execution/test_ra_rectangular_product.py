"""Packaged catalog, coordinator, replay, and export for the matrix product."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appb.rectangular_matrix_product"
_EVIDENCE = (
    "2x2|2x2|2x2|2|8|4|17,23;39,53|"
    "0,0,0:5;0,0,1:12;0,1,0:7;0,1,1:16;1,0,0:15;1,0,1:24;1,1,0:21;1,1,1:32"
)


def _request(action_id: str, left: list[list[int]], right: list[list[int]]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"left": left, "right": right},
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite" and type(scalar.value) is int
    return scalar


def test_ra_product_discovery_and_a_bad_matrix_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    appendix_b = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_B")
    appendix_c = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_C")
    assert appendix_b.experiment_ids[0] == _EXPERIMENT
    assert _EXPERIMENT not in appendix_c.experiment_ids
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("bad", [[1, 2]], [[101], [1]]),
    )
    assert rejected.state == "rejected" and rejected.result is None
    assert application.matrix_handler.calls == 0
    assert application.aggregation_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_product_replay_exports_exact_integers() -> None:
    application = compose()
    primary = application.coordinator.submit(
        "session-a",
        _request("primary", [[1, 2], [3, 4]], [[5, 7], [6, 8]]),
    )
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "multiplication_count").value == 8
    assert _scalar(primary, "addition_count").value == 4
    outputs = {item.output_id: item for item in primary.result.outputs}
    values = [row[2].value for row in outputs["product_entries"].table.rows]
    assert values == [17, 23, 39, 53]
    factors = [row[3].value for row in outputs["scalar_products"].table.rows]
    assert factors == [5, 12, 7, 16, 15, 24, 21, 32]
    assert application.matrix_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit(
        "session-a",
        _request("primary", [[1, 2], [3, 4]], [[5, 7], [6, 8]]),
    )
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.matrix_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "rectangular_matrix_product"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(483, 489), (484, 484), (490, 491)]
    labels = [ref.section_label for ref in provenance.source_refs]
    assert labels == ["AB-M10", "Figure B.1", "AB-E01"]
    text = " ".join(provenance.limitations)
    assert "AB-M10" in text and "483" in text and "489" in text
    assert "Figure B.1" in text and "484" in text and "AB-E01" in text
    assert "supplementary" in text
    assert "Output is 17,23;39,53." in text
    assert "Multiplications are 8." in text and "Additions are 4." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appb.rectangular_matrix_product_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/matrix-product.json")
    assert _finite(exported)
    assert '"state":"unavailable"' not in exported
    outer = application.coordinator.submit(
        "session-a",
        _request("outer", [[1], [2], [3]], [[4, 5]]),
    )
    outer_text = _export(application, outer.run_id, "exports/session-a/outer-product.json")
    assert _output(outer_text, "addition_count").scalar.value == 0
    assert _output(outer_text, "addition_count").scalar.state == "finite"
    assert application.matrix_handler.calls == 2
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-matrix-product.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.matrix_handler.calls == 2
    assert application.aggregation_handler.calls == 0
    assert application.runtime.acquire_count == 2  # type: ignore[attr-defined]


def _export(application: object, run_id: str, key: str) -> str:
    artifact = application.coordinator.export_run("session-a", run_id, key)  # type: ignore[attr-defined]
    body = application.storage.read(artifact.storage_key)  # type: ignore[attr-defined]
    assert body is not None
    text = body.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(text))
    assert exported.provenance is not None
    return text


def _output(text: str, output_id: str) -> object:
    exported = ExportEnvelope.model_validate(json.loads(text))
    return next(item for item in exported.results.outputs if item.output_id == output_id)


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
