"""Explicit lifecycle relation. Terminal states are absorbing."""

from utm_lab.contracts.errors import ContractViolation

TERMINAL_STATES = frozenset(
    {"succeeded", "failed", "cancelled", "rejected", "unsupported"}
)

LEGAL_TRANSITIONS: dict[str, frozenset[str]] = {
    "requested": frozenset({"validating", "cancelled", "failed"}),
    "validating": frozenset({"ready", "rejected", "unsupported", "cancelled", "failed"}),
    "ready": frozenset({"running", "cancelled", "unsupported", "failed"}),
    "running": frozenset({"cancelling", "succeeded", "failed", "cancelled"}),
    "cancelling": frozenset({"cancelled", "failed"}),
    "succeeded": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
    "rejected": frozenset(),
    "unsupported": frozenset(),
}


def ensure_transition(source: str, destination: str) -> None:
    allowed = LEGAL_TRANSITIONS.get(source)
    if allowed is None or destination not in allowed:
        raise ContractViolation(
            "INTERNAL_ERROR",
            f"illegal transition {source} -> {destination}",
        )
    if source in TERMINAL_STATES:
        raise ContractViolation("INTERNAL_ERROR", "terminal state is absorbing")
