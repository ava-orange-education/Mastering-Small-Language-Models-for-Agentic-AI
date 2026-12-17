"""Explicit clock for production Mode A runs."""

from datetime import UTC, datetime
from time import monotonic


class SystemClock:
    def monotonic(self) -> float:
        return monotonic()

    def timestamp(self) -> str:
        return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
