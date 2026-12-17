"""In-process Mode A runtime. It admits work and does not call a handler."""

from utm_lab.contracts.requests import PreflightReport, ResolvedRequest


class ModeARuntime:
    """Lease and preflight port for one headless process."""

    def __init__(self) -> None:
        self.acquire_count = 0
        self.release_count = 0
        self._open: dict[str, str] = {}

    def preflight(self, request: ResolvedRequest) -> PreflightReport:
        return PreflightReport(
            request_digest=request.request_digest,
            status="ready",
            authorization_checks=("mode_a",),
        )

    def authorize(self, request: ResolvedRequest) -> bool:
        return request.mode == "A"

    def acquire(self, run_id: str) -> str:
        self.acquire_count += 1
        lease_id = f"mode-a-{run_id}-{self.acquire_count}"
        self._open[lease_id] = run_id
        return lease_id

    def release(self, lease_id: str) -> None:
        self._open.pop(lease_id, None)
        self.release_count += 1

    def quarantine(self, lease_id: str) -> None:
        self._open.pop(lease_id, None)

    def confirm_quiescence(self, run_id: str) -> bool:
        del run_id
        return True

    def cleanup(self, run_id: str) -> bool:
        del run_id
        return True
