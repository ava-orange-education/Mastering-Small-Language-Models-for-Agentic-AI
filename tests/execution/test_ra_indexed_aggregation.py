"""Packaged catalog, coordinator, replay, and export for indexed aggregation."""

import json
import math

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "appa.finite_indexed_aggregation"
_EVIDENCE = "4|9|-150|-3|5|1|2,3|0:2;1:-3;2:5;3:5"
_PRODUCT = 10000000000000000


def _request(action_id: str, values: list[int]) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides={"values": values},
    )


def _scalar(run: object, output_id: str) -> object:
    result = run.result  # type: ignore[attr-defined]
    scalar = {item.output_id: item for item in result.outputs}[output_id].scalar
    assert scalar is not None and scalar.state == "finite" and type(scalar.value) is int
    return scalar


def test_ra_aggregation_discovery_and_a_bad_value_acquire_no_lease() -> None:
    application = compose()
    discovered = application.catalog.discover()
    found = [item for item in discovered if item.experiment_id == _EXPERIMENT]
    assert len(found) == 1
    assert found[0].experiment_version == "0.1.0"
    appendix = next(unit for unit in application.catalog.units if unit.unit_id == "Appendix_A")
    assert appendix.experiment_ids[4] == _EXPERIMENT
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit("session-a", _request("bad", [2, 101]))
    assert rejected.state == "rejected" and rejected.result is None
    assert application.aggregation_handler.calls == 0
    assert application.rotation_handler.calls == 0
    assert application.vector_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_ra_aggregation_replay_exports_exact_integers() -> None:
    application = compose()
    primary = application.coordinator.submit("session-a", _request("primary", [2, -3, 5, 5]))
    assert primary.state == "succeeded"
    assert primary.result is not None and primary.resolved_request is not None
    assert _scalar(primary, "sum").value == 9
    assert _scalar(primary, "product").value == -150
    outputs = {item.output_id: item for item in primary.result.outputs}
    assert outputs["minimum"].table.rows[0][0].value == -3
    assert [row[0].value for row in outputs["argmax"].table.rows] == [2, 3]
    assert [(row[0].value, row[1].value) for row in outputs["indexed_values"].table.rows] == [
        (0, 2),
        (1, -3),
        (2, 5),
        (3, 5),
    ]
    assert application.aggregation_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("primary", [2, -3, 5, 5]))
    assert replay.run_id == primary.run_id
    assert replay.result == primary.result
    assert application.aggregation_handler.calls == 1
    provenance = primary.result.provenance
    assert provenance.evidence_scope == "finite_indexed_aggregation"
    assert provenance.resolved_inputs_digest == primary.resolved_request.request_digest
    pages = [(ref.printed_pages.start, ref.printed_pages.end) for ref in provenance.source_refs]
    assert pages == [(452, 454), (452, 454)]
    assert [ref.section_label for ref in provenance.source_refs] == ["AA-M07", "AA-M08"]
    text = " ".join(provenance.limitations)
    assert "AA-M07" in text and "AA-M08" in text and "452" in text and "454" in text
    assert "supplementary" in text and "zero-based" in text
    assert "Sum is 9." in text and "Product is -150." in text
    assert "Maximum is 5 at 2,3." in text
    passed = [
        check
        for check in primary.result.checks
        if check.check_id == "appa.finite_indexed_aggregation_required_outputs"
    ]
    assert passed[0].status == "pass"
    assert passed[0].evidence_reference == _EVIDENCE
    exported = _export(application, primary.run_id, "exports/session-a/indexed-aggregation.json")
    assert _finite(exported)
    assert '"state":"unavailable"' not in exported
    hundreds = application.coordinator.submit("session-a", _request("hundreds", [100] * 8))
    hundred_text = _export(application, hundreds.run_id, "exports/session-a/hundred-product.json")
    assert str(_PRODUCT) in hundred_text
    assert "1e+16" not in hundred_text and "1e16" not in hundred_text
    zeros = application.coordinator.submit("session-a", _request("zeros", [0, 0]))
    zero_text = _export(application, zeros.run_id, "exports/session-a/zero-aggregation.json")
    assert _output(zero_text, "minimum").table.rows[0][0].state == "finite"
    assert _output(zero_text, "minimum").table.rows[0][0].value == 0
    assert '"state":"unavailable"' not in zero_text
    empty = application.coordinator.submit("session-a", _request("empty", []))
    empty_text = _export(application, empty.run_id, "exports/session-a/empty-aggregation.json")
    assert _output(empty_text, "sum").scalar.value == 0
    assert _output(empty_text, "product").scalar.value == 1
    assert _output(empty_text, "minimum").table.rows[0][0].state == "unavailable"
    assert _output(empty_text, "minimum").table.rows[0][0].reason_code == "empty_domain"
    assert '"state":"unavailable"' in empty_text and "empty_domain" in empty_text
    assert application.aggregation_handler.calls == 4
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run(
            "session-b",
            primary.run_id,
            "exports/stolen-aggregation.json",
        )
    assert denied.value.code == "POLICY_DENIED"
    assert application.aggregation_handler.calls == 4
    assert application.rotation_handler.calls == 0
    assert application.runtime.acquire_count == 4  # type: ignore[attr-defined]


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
