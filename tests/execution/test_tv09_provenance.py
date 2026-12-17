"""TV09 — resolved inputs, synthetic provenance, and sanitized diagnostics."""

import json

from tests.fixtures.mode_a import EchoHandler, check, request, world
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.execution.memory import InMemoryStorage


def test_tv09_committed_result_keeps_resolved_inputs_and_synthetic_provenance() -> None:
    coordinator, _handler, _runtime, _clock = world()
    snapshot = coordinator.submit("session-a", request(value=4))
    resolved = snapshot.resolved_request
    result = snapshot.result
    assert resolved is not None
    assert result is not None
    assert resolved.parameters == {"value": 4}
    assert result.request_digest == resolved.request_digest
    assert result.experiment_id == "synth.echo"
    assert result.experiment_version == "0.1.0"
    provenance = result.provenance
    assert provenance.contract_schema_version == "0.1.0"
    assert provenance.fixture_id == "synth.echo.fixture"
    assert provenance.fixture_revision == "0.1.0"
    assert provenance.resolved_inputs_digest == resolved.request_digest
    assert provenance.evidence_scope == "synthetic_mode_a"
    assert provenance.implementation_class == "supplementary"
    assert provenance.dependency_profile == "headless"
    assert provenance.model_applicable is False
    assert provenance.model_id is None
    assert provenance.seed_policy == "not_applicable"
    assert "measured" not in " ".join(provenance.limitations).lower() or "not a measured" in " ".join(
        provenance.limitations
    )
    assert any("not a measured scientific outcome" in item for item in provenance.limitations)


def test_tv09_failed_run_keeps_truthful_check_evidence() -> None:
    handler = EchoHandler()
    handler.checks = (check("fail"),)
    handler.explode = False
    coordinator, _handler, _runtime, _clock = world(handler=handler)
    snapshot = coordinator.submit("session-a", request())
    assert snapshot.state == "failed"
    assert snapshot.result is not None
    assert snapshot.result.terminal_state == "failed"
    assert snapshot.result.checks[0].status == "fail"
    assert snapshot.result.checks[0].reason == "synthetic truthful status"
    assert snapshot.diagnostic is not None
    assert snapshot.diagnostic.code == "OUTPUT_CONTRACT"
    assert "Traceback" not in snapshot.diagnostic.message


def test_tv09_export_matches_committed_provenance_and_hides_private_paths() -> None:
    handler = EchoHandler()
    handler.explode = True
    coordinator, _handler, runtime, _clock = world(handler=handler)
    failed = coordinator.submit("session-a", request())
    assert failed.diagnostic is not None
    assert "Chapter_01.md" not in failed.diagnostic.message
    assert "resources/" not in failed.diagnostic.message
    storage = InMemoryStorage()
    success, _success_handler, _success_runtime, _clock = world(storage=storage)
    snapshot = success.submit("session-a", request(value=2))
    artifact = success.export_run("session-a", snapshot.run_id, "exports/session-a/run.json")
    payload = storage.read(artifact.storage_key)
    assert payload is not None
    exported = ExportEnvelope.model_validate(json.loads(payload.decode("utf-8")))
    assert snapshot.result is not None
    assert exported.provenance == snapshot.result.provenance
    assert exported.results.request_digest == snapshot.result.request_digest
    text = payload.decode("utf-8")
    assert "resources/" not in text
    assert "Chapter_01.md" not in text
    assert runtime.acquire_count == 1
