"""Synchronous in-process Mode A coordinator.

The packaged catalog stays metadata-only. Runnable handlers are injected.
"""

import hashlib
import threading
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictStr

from utm_lab.catalog.loader import Catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.diagnostics import Diagnostic
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.ports import ProgressEvent, RunState
from utm_lab.contracts.records import (
    ArtifactRef,
    ExportEnvelope,
    LifecycleEvent,
    ResultEnvelope,
    RunRecord,
    validate_result_envelope,
)
from utm_lab.contracts.requests import (
    ResolvedRequest,
    RunRequest,
    build_resolved_request,
)
from utm_lab.contracts.serialize import canonical_json
from utm_lab.contracts.text import assert_public_text, assert_relative_storage_key
from utm_lab.execution.ports import (
    Clock,
    HandlerResult,
    ModeAHandler,
    ProvenancePort,
    RuntimePort,
    StoragePort,
)
from utm_lab.execution.transitions import TERMINAL_STATES, ensure_transition

_WAIT_SECONDS = 5.0
_DEFAULT_EVENT_LIMIT = 32


class RunSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: StrictStr
    run_id: StrictStr
    state: RunState
    resolved_request: ResolvedRequest | None = None
    record: RunRecord | None = None
    result: ResultEnvelope | None = None
    diagnostic: Diagnostic | None = None
    progress: tuple[ProgressEvent, ...] = ()
    events: tuple[LifecycleEvent, ...] = ()


@dataclass
class _Slot:
    session_id: str
    run_id: str
    state: str = "requested"
    identity: str | None = None
    resolved: ResolvedRequest | None = None
    result: ResultEnvelope | None = None
    diagnostic: Diagnostic | None = None
    preflight_status: str | None = None
    events: list[LifecycleEvent] = field(default_factory=list)
    progress: list[ProgressEvent] = field(default_factory=list)
    sequence: int = 0
    lease_id: str | None = None
    lease_released: bool = False
    lease_quarantined: bool = False
    cancellation_accepted: bool = False
    deadline_expired: bool = False
    deadline_at: float | None = None
    committed: bool = False
    handler_calls: int = 0
    ready: threading.Event = field(default_factory=threading.Event)


class _LiveContext:
    def __init__(
        self,
        coordinator: "Coordinator",
        session_id: str,
        run_id: str,
        resolved: ResolvedRequest,
    ) -> None:
        self._coordinator = coordinator
        self._session_id = session_id
        self._run_id = run_id
        self._resolved = resolved

    @property
    def resolved_request(self) -> ResolvedRequest:
        return self._resolved

    def cancellation_requested(self) -> bool:
        return self._coordinator.cancellation_requested(self._session_id, self._run_id)

    def deadline_expired(self) -> bool:
        return self._coordinator.deadline_expired(self._session_id, self._run_id)

    def emit_progress(self, event: ProgressEvent) -> None:
        self._coordinator.record_progress(self._session_id, self._run_id, event)


class Coordinator:
    """Session-scoped Mode A runs. Handlers and blocking ports run outside the state lock."""

    def __init__(
        self,
        *,
        catalog: Catalog,
        registry: dict[str, tuple[ExperimentDescriptor, ModeAHandler]],
        runtime: RuntimePort,
        clock: Clock,
        storage: StoragePort,
        provenance: ProvenancePort,
        max_events: int = _DEFAULT_EVENT_LIMIT,
        max_export_bytes: int = 262_144,
    ) -> None:
        self._catalog = catalog
        self._registry = registry
        self._runtime = runtime
        self._clock = clock
        self._storage = storage
        self._provenance = provenance
        self._max_events = max_events
        self._max_export_bytes = max_export_bytes
        self._lock = threading.Lock()
        self._slots: dict[tuple[str, str], _Slot] = {}
        self._runs: dict[tuple[str, str], _Slot] = {}
        self._counter = 0

    def submit(self, session_id: str, request: RunRequest) -> RunSnapshot:
        assert_public_text(session_id, "session_id")
        if request.mode != "A":
            raise ContractViolation("CAPABILITY_UNAVAILABLE", "B03 executes Mode A only")
        descriptor, handler = self._runnable(request.experiment_id)
        key = (session_id, request.action_id)
        with self._lock:
            slot = self._slots.get(key)
            if slot is None:
                self._counter += 1
                slot = _Slot(session_id=session_id, run_id=f"run-{self._counter}")
                self._append_event(slot, "requested", "reserved")
                self._slots[key] = slot
                self._runs[(session_id, slot.run_id)] = slot
                owner = True
            else:
                owner = False
        if not owner:
            return self._replay(slot, request, descriptor)
        return self._own(slot, request, descriptor, handler)

    def snapshot(self, session_id: str, run_id: str) -> RunSnapshot:
        with self._lock:
            return self._snapshot_locked(self._require(session_id, run_id))

    def request_cancellation(self, session_id: str, run_id: str) -> RunSnapshot:
        with self._lock:
            slot = self._require(session_id, run_id)
            if slot.state in TERMINAL_STATES or slot.committed:
                return self._snapshot_locked(slot)
            slot.cancellation_accepted = True
            if slot.state == "running":
                self._move(slot, "cancelling", "cancel-requested")
            elif slot.state != "cancelling":
                self._move(slot, "cancelled", "cancel-before-start")
                slot.committed = True
                slot.diagnostic = _diagnostic("CANCELLED", "cancelled before execution", "admission")
            return self._snapshot_locked(slot)

    def evaluate_deadline(self, session_id: str, run_id: str) -> RunSnapshot:
        now = self._clock.monotonic()
        with self._lock:
            slot = self._require(session_id, run_id)
            self._note_deadline(slot, now)
            if slot.deadline_expired and slot.state == "running":
                self._move(slot, "cancelling", "deadline")
                self._quarantine_locked(slot)
            return self._snapshot_locked(slot)

    def result(self, session_id: str, run_id: str) -> ResultEnvelope:
        with self._lock:
            slot = self._require(session_id, run_id)
            if slot.result is None:
                raise ContractViolation("OUTPUT_CONTRACT", "no committed result")
            return slot.result

    def record_progress(self, session_id: str, run_id: str, event: ProgressEvent) -> RunSnapshot:
        with self._lock:
            slot = self._require(session_id, run_id)
            if slot.state in TERMINAL_STATES or slot.committed:
                return self._snapshot_locked(slot)
            if len(slot.progress) < self._max_events:
                slot.progress.append(event)
            return self._snapshot_locked(slot)

    def cancellation_requested(self, session_id: str, run_id: str) -> bool:
        with self._lock:
            return self._require(session_id, run_id).cancellation_accepted

    def deadline_expired(self, session_id: str, run_id: str) -> bool:
        now = self._clock.monotonic()
        with self._lock:
            slot = self._require(session_id, run_id)
            self._note_deadline(slot, now)
            return slot.deadline_expired

    def export_run(self, session_id: str, run_id: str, storage_key: str) -> ArtifactRef:
        assert_relative_storage_key(storage_key)
        with self._lock:
            slot = self._require(session_id, run_id)
            if slot.result is None or slot.state not in TERMINAL_STATES:
                raise ContractViolation("ARTIFACT_FAILURE", "only a committed run can be exported")
            envelope = self._export_envelope(slot)
            payload = canonical_json(envelope.model_dump(mode="json")).encode("utf-8")
            if len(payload) > self._max_export_bytes:
                raise ContractViolation("RESOURCE_LIMIT", "export exceeds its byte limit")
            artifact = _artifact(slot.run_id, storage_key, payload)
            preserved = (slot.state, slot.result, slot.diagnostic)
        try:
            self._storage.publish(storage_key, payload)
        except Exception as exc:
            with self._lock:
                slot.state, slot.result, slot.diagnostic = preserved
            raise ContractViolation("ARTIFACT_FAILURE", "export publication failed") from exc
        return artifact

    def _own(
        self,
        slot: _Slot,
        request: RunRequest,
        descriptor: ExperimentDescriptor,
        handler: ModeAHandler,
    ) -> RunSnapshot:
        resolved, failure = self._resolve(slot, request, descriptor)
        self._publish_identity(slot, request, resolved)
        if failure is not None or resolved is None:
            return self._reject_resolution(slot, failure)
        blocked = self._admit(slot, resolved)
        if blocked is not None:
            return blocked
        if not self._begin_running(slot, resolved):
            return self.snapshot(slot.session_id, slot.run_id)
        outcome = self._invoke(slot, handler)
        return self._finish(slot, descriptor, resolved, outcome)

    def _replay(self, slot: _Slot, request: RunRequest, descriptor: ExperimentDescriptor) -> RunSnapshot:
        if not slot.ready.wait(_WAIT_SECONDS):
            raise ContractViolation("INTERNAL_ERROR", "run reservation was not published")
        identity = self._identity(request, descriptor, self._resolve(slot, request, descriptor)[0])
        with self._lock:
            if slot.identity != identity:
                raise ContractViolation("POLICY_DENIED", "conflicting action identity")
            return self._snapshot_locked(slot)

    def _resolve(
        self,
        slot: _Slot,
        request: RunRequest,
        descriptor: ExperimentDescriptor,
    ) -> tuple[ResolvedRequest | None, ContractViolation | None]:
        try:
            resolved = build_resolved_request(
                descriptor,
                request.parameter_overrides,
                run_id=slot.run_id,
                action_id=request.action_id,
                mode=request.mode,
                preset_id=request.preset_id,
                backend=request.backend,
                device=request.device,
                dtype=request.dtype,
                seed=request.seed,
            )
        except ContractViolation as exc:
            return None, exc
        return resolved, None

    def _publish_identity(
        self,
        slot: _Slot,
        request: RunRequest,
        resolved: ResolvedRequest | None,
    ) -> None:
        identity = resolved.request_digest if resolved is not None else _raw_identity(request)
        with self._lock:
            slot.identity = identity
            if resolved is not None:
                slot.resolved = resolved
        slot.ready.set()

    def _reject_resolution(self, slot: _Slot, failure: ContractViolation | None) -> RunSnapshot:
        code = "INVALID_PARAMETER" if failure is None else failure.code
        state = "unsupported" if code == "CAPABILITY_UNAVAILABLE" else "rejected"
        message = "request was not admitted" if failure is None else "request failed validation"
        with self._lock:
            if slot.state == "requested":
                self._move(slot, "validating", "resolve")
            if slot.state not in TERMINAL_STATES:
                self._move(slot, state, "resolve")
                slot.committed = True
                slot.diagnostic = _diagnostic(code, message, "resolve")
            return self._snapshot_locked(slot)

    def _admit(self, slot: _Slot, resolved: ResolvedRequest) -> RunSnapshot | None:
        with self._lock:
            if slot.state in TERMINAL_STATES:
                return self._snapshot_locked(slot)
            if slot.state == "requested":
                self._move(slot, "validating", "preflight")
        report = self._runtime.preflight(resolved)
        authorized = self._runtime.authorize(resolved)
        with self._lock:
            if slot.state in TERMINAL_STATES:
                return self._snapshot_locked(slot)
            slot.preflight_status = report.status
            if report.status == "unsupported" or not authorized:
                code = "POLICY_DENIED" if report.status != "unsupported" and not authorized else "CAPABILITY_UNAVAILABLE"
                state = "unsupported"
                if not authorized and report.status == "ready":
                    code = "POLICY_DENIED"
                    state = "rejected"
                self._move(slot, state, "preflight")
                slot.committed = True
                slot.diagnostic = _diagnostic(code, "execution was not admitted", "preflight")
                return self._snapshot_locked(slot)
            if report.status == "rejected":
                self._move(slot, "rejected", "preflight")
                slot.committed = True
                slot.diagnostic = _diagnostic("INVALID_PARAMETER", "preflight rejected the request", "preflight")
                return self._snapshot_locked(slot)
            if slot.cancellation_accepted:
                if slot.state not in TERMINAL_STATES:
                    self._move(slot, "cancelled", "cancel-before-start")
                slot.committed = True
                slot.diagnostic = _diagnostic("CANCELLED", "cancelled before execution", "admission")
                return self._snapshot_locked(slot)
        now = self._clock.monotonic()
        with self._lock:
            if slot.state in TERMINAL_STATES:
                return self._snapshot_locked(slot)
            self._note_deadline(slot, now)
            if slot.deadline_expired:
                self._move(slot, "failed", "deadline-before-start")
                slot.committed = True
                slot.diagnostic = _diagnostic("TIME_LIMIT", "deadline expired before execution", "admission")
                return self._snapshot_locked(slot)
            self._move(slot, "ready", "admitted")
            return None

    def _begin_running(self, slot: _Slot, resolved: ResolvedRequest) -> bool:
        lease_id = self._runtime.acquire(resolved.run_id)
        now = self._clock.monotonic()
        with self._lock:
            slot.lease_id = lease_id
            if slot.state in TERMINAL_STATES:
                self._release_or_quarantine_locked(slot, safe=slot.state == "cancelled")
                return False
            if slot.cancellation_accepted:
                self._move(slot, "cancelled", "cancel-before-start")
                slot.committed = True
                slot.diagnostic = _diagnostic("CANCELLED", "cancelled before execution", "admission")
                self._release_or_quarantine_locked(slot, safe=True)
                return False
            slot.deadline_at = now + resolved.budgets.max_wall_time_seconds
            self._note_deadline(slot, now)
            if slot.deadline_expired:
                self._move(slot, "failed", "deadline-before-start")
                slot.committed = True
                slot.diagnostic = _diagnostic("TIME_LIMIT", "deadline expired before execution", "admission")
                self._release_or_quarantine_locked(slot, safe=True)
                return False
            self._move(slot, "running", "start")
            return True

    def _invoke(self, slot: _Slot, handler: ModeAHandler) -> HandlerResult | Diagnostic:
        assert slot.resolved is not None
        context = _LiveContext(self, slot.session_id, slot.run_id, slot.resolved)
        try:
            with self._lock:
                slot.handler_calls += 1
            return handler.execute(context)
        except Exception:  # noqa: BLE001 - public snapshots must not carry handler text
            return _diagnostic("INTERNAL_ERROR", "handler failed", "execution")

    def _finish(
        self,
        slot: _Slot,
        descriptor: ExperimentDescriptor,
        resolved: ResolvedRequest,
        outcome: HandlerResult | Diagnostic,
    ) -> RunSnapshot:
        now = self._clock.monotonic()
        quiescent = self._runtime.confirm_quiescence(resolved.run_id)
        cleanup_ok = self._runtime.cleanup(resolved.run_id) if quiescent else False
        with self._lock:
            self._note_deadline(slot, now)
            if slot.committed or slot.state in TERMINAL_STATES:
                return self._snapshot_locked(slot)
            if not quiescent:
                if slot.state == "running":
                    self._move(slot, "cancelling", "not-quiescent")
                self._quarantine_locked(slot)
                slot.diagnostic = _diagnostic(
                    "TIME_LIMIT" if slot.deadline_expired else "CANCEL_REQUESTED",
                    "execution is not confirmed quiescent",
                    "stop",
                )
                return self._snapshot_locked(slot)
            if not cleanup_ok:
                self._move(slot, "failed", "cleanup")
                slot.committed = True
                slot.diagnostic = _diagnostic("CLEANUP_FAILURE", "cleanup failed after quiescence", "cleanup")
                self._quarantine_locked(slot)
                return self._snapshot_locked(slot)
            if slot.deadline_expired:
                return self._commit_failure(slot, descriptor, resolved, "TIME_LIMIT", "execution deadline expired")
            if slot.cancellation_accepted:
                self._release_locked(slot)
                self._move(slot, "cancelled", "cancelled")
                slot.committed = True
                slot.diagnostic = _diagnostic("CANCELLED", "cancellation was honored", "stop")
                return self._snapshot_locked(slot)
            if isinstance(outcome, Diagnostic):
                return self._commit_failure(slot, descriptor, resolved, outcome.code, outcome.message)
            return self._commit_success(slot, descriptor, resolved, outcome)

    def _commit_success(
        self,
        slot: _Slot,
        descriptor: ExperimentDescriptor,
        resolved: ResolvedRequest,
        outcome: HandlerResult,
    ) -> RunSnapshot:
        envelope = self._envelope(slot, descriptor, resolved, "succeeded", outcome.outputs, outcome.checks)
        try:
            validate_result_envelope(envelope, descriptor)
            encoded = canonical_json(envelope.model_dump(mode="json")).encode("utf-8")
            if len(encoded) > resolved.budgets.max_inline_result_bytes:
                raise ContractViolation("RESOURCE_LIMIT", "result exceeds its byte limit")
        except ContractViolation as exc:
            return self._commit_failure(
                slot,
                descriptor,
                resolved,
                exc.code,
                "result failed validation",
                outcome,
            )
        self._release_locked(slot)
        if slot.cancellation_accepted or slot.deadline_expired:
            return self._discard_provisional_success(slot, descriptor, resolved, outcome)
        self._move(slot, "succeeded", "commit")
        slot.result = envelope
        slot.committed = True
        return self._snapshot_locked(slot)

    def _discard_provisional_success(
        self,
        slot: _Slot,
        descriptor: ExperimentDescriptor,
        resolved: ResolvedRequest,
        outcome: HandlerResult,
    ) -> RunSnapshot:
        if slot.deadline_expired:
            return self._commit_failure(
                slot,
                descriptor,
                resolved,
                "TIME_LIMIT",
                "execution deadline expired",
                outcome,
            )
        if slot.state == "running":
            self._move(slot, "cancelling", "cancel-requested")
        if slot.state == "cancelling":
            self._move(slot, "cancelled", "cancelled")
        slot.committed = True
        slot.result = None
        slot.diagnostic = _diagnostic("CANCELLED", "provisional success was discarded", "stop")
        return self._snapshot_locked(slot)

    def _commit_failure(
        self,
        slot: _Slot,
        descriptor: ExperimentDescriptor,
        resolved: ResolvedRequest,
        code: str,
        message: str,
        outcome: HandlerResult | None = None,
    ) -> RunSnapshot:
        outputs = () if outcome is None else outcome.outputs
        checks = () if outcome is None else outcome.checks
        envelope = self._envelope(slot, descriptor, resolved, "failed", outputs, checks)
        try:
            validate_result_envelope(envelope, descriptor)
            slot.result = envelope
        except ContractViolation:
            slot.result = None
        self._release_locked(slot)
        if slot.state == "cancelling" or slot.state == "running":
            self._move(slot, "failed", "fail")
        slot.committed = True
        slot.diagnostic = _diagnostic(code, message, "commit")
        return self._snapshot_locked(slot)

    def _envelope(
        self,
        slot: _Slot,
        descriptor: ExperimentDescriptor,
        resolved: ResolvedRequest,
        terminal_state: str,
        outputs: tuple[Any, ...],
        checks: tuple[Any, ...],
    ) -> ResultEnvelope:
        return ResultEnvelope(
            contract_schema_version=resolved.contract_schema_version,
            run_id=slot.run_id,
            request_digest=resolved.request_digest,
            experiment_id=resolved.experiment_id,
            experiment_version=resolved.experiment_version,
            terminal_state=terminal_state,  # type: ignore[arg-type]
            provenance=self._provenance.build(descriptor, resolved),
            outputs=outputs,
            checks=checks,
        )

    def _export_envelope(self, slot: _Slot) -> ExportEnvelope:
        assert slot.resolved is not None
        assert slot.result is not None
        return ExportEnvelope(
            contract_schema_version=slot.resolved.contract_schema_version,
            run_id=slot.run_id,
            terminal_state=slot.result.terminal_state,
            normalized_parameters=dict(slot.resolved.parameters),
            provenance=slot.result.provenance,
            results=slot.result,
        )

    def _begin_running_release_on_stop(self, slot: _Slot) -> None:
        self._release_or_quarantine_locked(slot, safe=True)

    def _release_or_quarantine_locked(self, slot: _Slot, *, safe: bool) -> None:
        if slot.lease_id is None or slot.lease_released or slot.lease_quarantined:
            return
        if safe:
            self._release_locked(slot)
        else:
            self._quarantine_locked(slot)

    def _release_locked(self, slot: _Slot) -> None:
        if slot.lease_id is None or slot.lease_released or slot.lease_quarantined:
            return
        lease_id = slot.lease_id
        slot.lease_released = True
        self._lock.release()
        try:
            self._runtime.release(lease_id)
        finally:
            self._lock.acquire()

    def _quarantine_locked(self, slot: _Slot) -> None:
        if slot.lease_id is None or slot.lease_released or slot.lease_quarantined:
            return
        lease_id = slot.lease_id
        slot.lease_quarantined = True
        self._lock.release()
        try:
            self._runtime.quarantine(lease_id)
        finally:
            self._lock.acquire()

    def _note_deadline(self, slot: _Slot, now: float) -> None:
        if slot.deadline_at is not None and now >= slot.deadline_at:
            slot.deadline_expired = True

    def _runnable(self, experiment_id: str) -> tuple[ExperimentDescriptor, ModeAHandler]:
        registered = self._registry.get(experiment_id)
        if registered is not None:
            descriptor, handler = registered
            if descriptor.availability != "available":
                raise ContractViolation("UNKNOWN_EXPERIMENT", "planned experiments cannot be executed")
            return descriptor, handler
        for experiment in self._catalog.discover():
            if experiment.experiment_id == experiment_id:
                if experiment.availability != "available":
                    raise ContractViolation(
                        "UNKNOWN_EXPERIMENT",
                        "planned experiments cannot be executed",
                    )
                raise ContractViolation("UNKNOWN_EXPERIMENT", "no production handler is bound")
        raise ContractViolation("UNKNOWN_EXPERIMENT", "unknown experiment")

    def _identity(
        self,
        request: RunRequest,
        descriptor: ExperimentDescriptor,
        resolved: ResolvedRequest | None,
    ) -> str:
        if resolved is not None:
            return resolved.request_digest
        return _raw_identity(request)

    def _require(self, session_id: str, run_id: str) -> _Slot:
        slot = self._runs.get((session_id, run_id))
        if slot is None:
            raise ContractViolation("POLICY_DENIED", "run is not visible in this session")
        return slot

    def _move(self, slot: _Slot, destination: str, stage: str) -> None:
        ensure_transition(slot.state, destination)
        slot.state = destination
        self._append_event(slot, destination, stage)

    def _append_event(self, slot: _Slot, state: str, stage: str) -> None:
        if len(slot.events) >= self._max_events:
            return
        slot.events.append(
            LifecycleEvent(
                run_id=slot.run_id,
                sequence=slot.sequence,
                state=state,  # type: ignore[arg-type]
                observed_at=self._clock.timestamp(),
                stage=stage,
            )
        )
        slot.sequence += 1

    def _snapshot_locked(self, slot: _Slot) -> RunSnapshot:
        record = None
        if slot.resolved is not None:
            record = RunRecord(
                run_id=slot.run_id,
                request_digest=slot.resolved.request_digest,
                state=slot.state,  # type: ignore[arg-type]
                sequence=slot.sequence,
                events=tuple(slot.events),
                terminal_diagnostic=slot.diagnostic,
                progress=tuple(slot.progress),
            )
        return RunSnapshot(
            session_id=slot.session_id,
            run_id=slot.run_id,
            state=slot.state,  # type: ignore[arg-type]
            resolved_request=slot.resolved,
            record=record,
            result=slot.result,
            diagnostic=slot.diagnostic,
            progress=tuple(slot.progress),
            events=tuple(slot.events),
        )


def _raw_identity(request: RunRequest) -> str:
    payload = request.model_dump(mode="json")
    if _contains_surrogate(payload):
        payload = {
            "action_id": request.action_id,
            "experiment_id": request.experiment_id,
            "rejected": "lone_surrogate",
        }
    encoded = canonical_json(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _contains_surrogate(value: object) -> bool:
    if isinstance(value, str):
        return any(0xD800 <= ord(character) <= 0xDFFF for character in value)
    if isinstance(value, dict):
        return any(_contains_surrogate(item) for item in (*value, *value.values()))
    if isinstance(value, (list, tuple)):
        return any(_contains_surrogate(item) for item in value)
    return False


def _diagnostic(code: str, message: str, stage: str) -> Diagnostic:
    return Diagnostic(
        code=code,  # type: ignore[arg-type]
        severity="error",
        stage=stage,
        message=message,
        recoverable=False,
        cause_category=code,
        suggested_action="Inspect the sanitized diagnostic and submit a new action if needed.",
    )


def _artifact(run_id: str, storage_key: str, payload: bytes) -> ArtifactRef:
    return ArtifactRef(
        artifact_id=f"export-{run_id}",
        owning_run_id=run_id,
        logical_type="export",
        media_type="application/json",
        storage_key=storage_key,
        byte_size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )
