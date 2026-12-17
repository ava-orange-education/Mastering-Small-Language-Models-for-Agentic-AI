"""E06 and E08 interfaces. No runner, worker, or thread signalling."""

from typing import Literal, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from utm_lab.contracts.requests import ResolvedRequest

RunState = Literal[
    "requested",
    "validating",
    "ready",
    "running",
    "cancelling",
    "succeeded",
    "failed",
    "cancelled",
    "rejected",
    "unsupported",
]


class CancellationToken(BaseModel):
    """Passive cancellation data. It does not signal threads or change run state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    token_id: StrictStr
    cancellation_requested: bool = False


class RunContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: StrictStr
    resolved_request: ResolvedRequest
    rng_port: None = None
    clock_port: None = None
    progress_sink: None = None
    cancellation_port: CancellationToken | None = None
    artifact_writer_port: None = None


class ExperimentOutput(BaseModel):
    """Uncommitted output collection. Commitment stays outside B02."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    output_ids: tuple[str, ...] = ()


class ExperimentHandler(Protocol):
    def execute(self, context: RunContext) -> ExperimentOutput:
        """Handlers are not registered or called in B02."""


class ProgressEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: StrictStr
    completed: StrictInt | None = None
    total: StrictInt | None = None
    unit: StrictStr | None = None
    message: StrictStr | None = None
    elapsed_seconds: StrictFloat | None = None

    @model_validator(mode="after")
    def bounds(self) -> "ProgressEvent":
        if self.completed is not None and self.completed < 0:
            raise ValueError("completed must be nonnegative")
        if self.total is not None:
            if self.total <= 0:
                raise ValueError("a known total must be positive")
            if self.completed is not None and self.completed > self.total:
                raise ValueError("completed cannot exceed total")
        if self.elapsed_seconds is not None and self.elapsed_seconds < 0:
            raise ValueError("elapsed time cannot be negative")
        return self
