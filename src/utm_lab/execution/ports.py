"""Narrow ports injected into the Mode A coordinator."""

from typing import Protocol

from pydantic import BaseModel, ConfigDict

from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.records import CheckEvidence, OutputValue, Provenance
from utm_lab.contracts.requests import PreflightReport, ResolvedRequest


class HandlerResult(BaseModel):
    """Uncommitted handler payload. The coordinator decides terminal commitment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outputs: tuple[OutputValue, ...] = ()
    checks: tuple[CheckEvidence, ...] = ()


class ExecutionContext(Protocol):
    @property
    def resolved_request(self) -> ResolvedRequest:
        """Resolved inputs captured before handler invocation."""

    def cancellation_requested(self) -> bool:
        """Return whether cancellation was accepted for this run."""

    def deadline_expired(self) -> bool:
        """Return whether the injected clock is past the run deadline."""


class ModeAHandler(Protocol):
    def execute(self, context: ExecutionContext) -> HandlerResult:
        """Run one admitted request. The coordinator commits the returned payload."""


class Clock(Protocol):
    def monotonic(self) -> float:
        """Monotonic seconds for deadlines and elapsed time."""

    def timestamp(self) -> str:
        """Explicit recorded timestamp. The coordinator does not read the wall clock."""


class RuntimePort(Protocol):
    def preflight(self, request: ResolvedRequest) -> PreflightReport:
        """Recheck capability and budgets. This must not execute the handler."""

    def authorize(self, request: ResolvedRequest) -> bool:
        """Return whether explicit authorization allows Mode A execution."""

    def acquire(self, run_id: str) -> str:
        """Acquire one lease after admission. Return its id."""

    def release(self, lease_id: str) -> None:
        """Release a safe lease exactly once."""

    def quarantine(self, lease_id: str) -> None:
        """Keep an unsafe lease unavailable for reuse."""

    def confirm_quiescence(self, run_id: str) -> bool:
        """Return whether handler execution has stopped."""

    def cleanup(self, run_id: str) -> bool:
        """Return whether cleanup completed safely."""


class StoragePort(Protocol):
    def publish(self, storage_key: str, content: bytes) -> None:
        """Atomically publish export bytes or raise without leaving a partial object."""

    def read(self, storage_key: str) -> bytes | None:
        """Return published bytes, if the key was committed."""


class ProvenancePort(Protocol):
    def build(
        self,
        experiment: ExperimentDescriptor,
        request: ResolvedRequest,
    ) -> Provenance:
        """Build provenance from the resolved request and execution context."""
