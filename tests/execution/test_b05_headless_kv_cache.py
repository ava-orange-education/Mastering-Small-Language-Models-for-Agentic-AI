"""B05 headless route: packaged catalog, production handler, and B04 estimator."""

import hashlib
import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest
from utm_lab.execution.runtime import ModeARuntime

_EXPERIMENT = "ch01.kv_cache_estimator"
_REFERENCE = {
    "layers": 12,
    "kv_heads": 4,
    "head_dim": 64,
    "batch": 1,
    "bytes_per_element": 2,
}


class RecordingRuntime:
    """Counts lease traffic and delegates admission to the production runtime."""

    def __init__(self, inner: ModeARuntime) -> None:
        self.inner = inner
        self.acquire_count = 0
        self.release_count = 0

    def preflight(self, request: object):
        return self.inner.preflight(request)  # type: ignore[arg-type]

    def authorize(self, request: object) -> bool:
        return self.inner.authorize(request)  # type: ignore[arg-type]

    def acquire(self, run_id: str) -> str:
        self.acquire_count += 1
        return self.inner.acquire(run_id)

    def release(self, lease_id: str) -> None:
        self.release_count += 1
        self.inner.release(lease_id)

    def quarantine(self, lease_id: str) -> None:
        self.inner.quarantine(lease_id)

    def confirm_quiescence(self, run_id: str) -> bool:
        return self.inner.confirm_quiescence(run_id)

    def cleanup(self, run_id: str) -> bool:
        return self.inner.cleanup(run_id)


def _app(max_export_bytes: int = 262_144):
    runtime = RecordingRuntime(ModeARuntime())
    application = compose(runtime=runtime, max_export_bytes=max_export_bytes)
    return application, runtime


def _request(action_id: str, preset_id: str | None = None, **overrides: object) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        preset_id=preset_id,
        parameter_overrides=dict(overrides),
    )


def _output(snapshot: object, output_id: str) -> object:
    result = snapshot.result  # type: ignore[attr-defined]
    assert result is not None
    matches = [item for item in result.outputs if item.output_id == output_id]
    assert len(matches) == 1
    assert matches[0].scalar is not None
    return matches[0].scalar.value


def test_b05_tv01_composition_and_discovery_stay_idle() -> None:
    application = compose()
    assert len(application.catalog.units) == 21
    experiment = application.catalog.discover()[0]
    assert experiment.experiment_id == _EXPERIMENT
    assert experiment.availability == "available"
    assert experiment.experiment_version == "0.1.0"
    assert application.handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]
    application.catalog.discover()
    assert application.handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_b05_tv03_tv08_tv11_approved_presets_commit_analytical_results() -> None:
    application, runtime = _app()
    experiment = application.catalog.discover()[0]
    presets = {preset.preset_id: preset.values for preset in experiment.presets}
    assert presets["reference_dimensions"]["cached_tokens"] == 512
    assert presets["reference_tokens_1024"]["cached_tokens"] == 1024
    for values in (presets["reference_dimensions"], presets["reference_tokens_1024"]):
        for key, expected in _REFERENCE.items():
            assert values[key] == expected
    short = application.coordinator.submit(
        "session-a",
        _request("tokens-512", "reference_dimensions"),
    )
    long = application.coordinator.submit(
        "session-a",
        _request("tokens-1024", "reference_tokens_1024"),
    )
    assert short.state == "succeeded"
    assert long.state == "succeeded"
    assert short.resolved_request is not None and long.resolved_request is not None
    assert short.resolved_request.parameters["cached_tokens"] == 512
    assert long.resolved_request.parameters["cached_tokens"] == 1024
    assert type(_output(short, "kv_cache_bytes")) is int
    assert _output(short, "kv_cache_bytes") == 6_291_456
    assert type(_output(short, "kv_cache_mib")) is float
    assert _output(short, "kv_cache_mib") == 6.0
    assert _output(long, "kv_cache_bytes") == 12_582_912
    assert _output(long, "kv_cache_mib") == 12.0
    for snapshot in (short, long):
        assert snapshot.result is not None
        passed = [
            check
            for check in snapshot.result.checks
            if check.check_id == "ch01.required_outputs" and check.scope == "per_run"
        ]
        assert len(passed) == 1
        assert passed[0].revision == "0.1.0"
        assert passed[0].status == "pass"
        provenance = snapshot.result.provenance
        assert provenance.evidence_scope == "analytical_kv_cache_payload"
        assert provenance.contract_schema_version == "0.1.0"
        assert provenance.experiment_version == "0.1.0"
        assert provenance.resolved_inputs_digest == snapshot.resolved_request.request_digest
        assert provenance.model_applicable is False
        text = " ".join(provenance.limitations)
        assert "analytical KV-cache payload estimate" in text
        assert "The factor 2 counts keys and values." in provenance.limitations
        assert "Cached sequences have equal length." in provenance.limitations
        assert "model weights" in text and "runtime workspaces" in text
        chapter = provenance.source_refs[0]
        assert chapter.section_label == "C01-M04 KV cache size"
        assert chapter.printed_pages.start == 5
        assert chapter.printed_pages.end == 6
        assert chapter.source_revision == "V15"
    assert application.handler.calls == 2
    assert runtime.acquire_count == 2
    assert runtime.release_count == 2
    assert application.storage.publish_count == 0


def test_b05_tv07_invalid_and_over_cap_requests_do_not_start() -> None:
    application, runtime = _app()
    invalid = application.coordinator.submit("session-a", _request("bad-type", layers=True))
    over_cap = application.coordinator.submit("session-a", _request("over-cap", cached_tokens=2000))
    assert invalid.state == "rejected"
    assert over_cap.state == "rejected"
    assert invalid.diagnostic is not None and invalid.diagnostic.code == "INVALID_PARAMETER"
    assert over_cap.diagnostic is not None and over_cap.diagnostic.code == "INVALID_PARAMETER"
    assert application.handler.calls == 0
    assert runtime.acquire_count == 0


def test_b05_tv06_tv09_replay_and_a_second_action_keep_the_first_run_frozen() -> None:
    application, runtime = _app()
    original = application.coordinator.submit(
        "session-a",
        _request("tokens-512", "reference_dimensions"),
    )
    replay = application.coordinator.submit(
        "session-a",
        _request("tokens-512", "reference_dimensions"),
    )
    assert replay.run_id == original.run_id
    assert replay.result == original.result
    assert application.handler.calls == 1
    assert runtime.acquire_count == 1
    other = application.coordinator.submit(
        "session-a",
        _request("tokens-1024", "reference_tokens_1024"),
    )
    assert other.run_id != original.run_id
    assert other.resolved_request is not None and original.resolved_request is not None
    assert other.resolved_request.request_digest != original.resolved_request.request_digest
    frozen = application.coordinator.snapshot("session-a", original.run_id)
    assert frozen.resolved_request == original.resolved_request
    assert frozen.result == original.result
    assert frozen.result is not None and original.result is not None
    assert frozen.result.provenance == original.result.provenance
    assert _output(frozen, "kv_cache_bytes") == 6_291_456
    assert application.handler.calls == 2
    assert runtime.acquire_count == 2


def test_b05_tv10_export_is_explicit_scoped_and_does_not_rerun() -> None:
    application, runtime = _app()
    snapshot = application.coordinator.submit(
        "session-a",
        _request("tokens-512", "reference_dimensions"),
    )
    assert application.storage.publish_count == 0
    artifact = application.coordinator.export_run(
        "session-a",
        snapshot.run_id,
        "exports/session-a/run.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    assert artifact.byte_size == len(payload)
    assert artifact.sha256 == hashlib.sha256(payload).hexdigest()
    exported = ExportEnvelope.model_validate(json.loads(payload.decode("utf-8")))
    assert snapshot.result is not None
    assert exported.provenance == snapshot.result.provenance
    assert exported.results.request_digest == snapshot.result.request_digest
    assert exported.terminal_state == "succeeded"
    text = payload.decode("utf-8")
    assert "resources/" not in text
    assert "Chapter_01.md" not in text
    assert "Traceback" not in text
    with pytest.raises(ContractViolation, match="not visible") as denied:
        application.coordinator.export_run("session-b", snapshot.run_id, "exports/stolen.json")
    assert denied.value.code == "POLICY_DENIED"
    with pytest.raises(ValueError):
        application.coordinator.export_run("session-a", snapshot.run_id, "exports/../secret.json")
    assert application.storage.read("exports/stolen.json") is None
    assert application.handler.calls == 1
    assert runtime.acquire_count == 1
    assert application.coordinator.snapshot("session-a", snapshot.run_id).result == snapshot.result
    bounded, _bounded_runtime = _app(max_export_bytes=16)
    committed = bounded.coordinator.submit(
        "session-a",
        _request("tokens-512", "reference_dimensions"),
    )
    with pytest.raises(ContractViolation, match="byte limit") as oversized:
        bounded.coordinator.export_run("session-a", committed.run_id, "exports/too-big.json")
    assert oversized.value.code == "RESOURCE_LIMIT"
    assert bounded.storage.publish_count == 0
    assert bounded.handler.calls == 1
    assert bounded.coordinator.snapshot("session-a", committed.run_id).result == committed.result
