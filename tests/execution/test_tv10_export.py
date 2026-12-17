"""TV10 — scoped canonical export, isolation, and publication failure."""

import hashlib
import json

import pytest

from tests.fixtures.mode_a import FailingStorage, request, world
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.execution.memory import InMemoryStorage


def test_tv10_successful_export_matches_bytes_and_sha256() -> None:
    storage = InMemoryStorage()
    coordinator, handler, _runtime, _clock = world(storage=storage)
    snapshot = coordinator.submit("session-a", request())
    artifact = coordinator.export_run("session-a", snapshot.run_id, "exports/session-a/run.json")
    payload = storage.read(artifact.storage_key)
    assert payload is not None
    assert artifact.byte_size == len(payload)
    assert artifact.sha256 == hashlib.sha256(payload).hexdigest()
    exported = ExportEnvelope.model_validate(json.loads(payload.decode("utf-8")))
    assert exported.schema_id == "utm.contracts"
    assert exported.run_id == snapshot.run_id
    assert exported.terminal_state == "succeeded"
    assert exported.normalized_parameters == {"value": 1}
    assert snapshot.result is not None
    assert exported.provenance == snapshot.result.provenance
    assert handler.calls == 1


def test_tv10_cross_session_export_is_denied_before_write() -> None:
    storage = InMemoryStorage()
    coordinator, _handler, _runtime, _clock = world(storage=storage)
    snapshot = coordinator.submit("session-a", request())
    with pytest.raises(ContractViolation, match="not visible") as caught:
        coordinator.export_run("session-b", snapshot.run_id, "exports/stolen.json")
    assert caught.value.code == "POLICY_DENIED"
    assert storage.publish_count == 0
    assert storage.read("exports/stolen.json") is None


@pytest.mark.parametrize(
    "storage_key",
    [
        "/tmp/export.json",
        "exports/../secret.json",
        "resources/knowledge/export.json",
        "exports/../../outside.json",
    ],
)
def test_tv10_invalid_destinations_are_rejected_before_write(storage_key: str) -> None:
    storage = InMemoryStorage()
    coordinator, _handler, _runtime, _clock = world(storage=storage)
    snapshot = coordinator.submit("session-a", request())
    with pytest.raises(ValueError):
        coordinator.export_run("session-a", snapshot.run_id, storage_key)
    assert storage.publish_count == 0


def test_tv10_oversized_export_is_rejected_before_publication() -> None:
    storage = InMemoryStorage()
    coordinator, _handler, _runtime, _clock = world(storage=storage, max_export_bytes=16)
    snapshot = coordinator.submit("session-a", request())
    with pytest.raises(ContractViolation, match="byte limit") as caught:
        coordinator.export_run("session-a", snapshot.run_id, "exports/too-big.json")
    assert caught.value.code == "RESOURCE_LIMIT"
    assert storage.publish_count == 0
    assert snapshot.state == "succeeded"


def test_tv10_storage_failure_preserves_the_committed_run_and_retry_skips_the_handler() -> None:
    storage = FailingStorage()
    coordinator, handler, _runtime, _clock = world(storage=storage)
    snapshot = coordinator.submit("session-a", request())
    digest = snapshot.result.request_digest if snapshot.result is not None else ""
    with pytest.raises(ContractViolation, match="publication failed") as caught:
        coordinator.export_run("session-a", snapshot.run_id, "exports/session-a/run.json")
    assert caught.value.code == "ARTIFACT_FAILURE"
    assert storage.read("exports/session-a/run.json") is None
    preserved = coordinator.snapshot("session-a", snapshot.run_id)
    assert preserved.state == "succeeded"
    assert preserved.result == snapshot.result
    assert preserved.result is not None
    assert preserved.result.request_digest == digest
    storage.fail = False
    artifact = coordinator.export_run("session-a", snapshot.run_id, "exports/session-a/run.json")
    payload = storage.read(artifact.storage_key)
    assert payload is not None
    assert artifact.sha256 == hashlib.sha256(payload).hexdigest()
    assert handler.calls == 1
    assert storage.attempts == 2
