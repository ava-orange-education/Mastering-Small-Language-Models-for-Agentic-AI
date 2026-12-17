"""Synthetic Mode A descriptor, handler, clock, and runtime. Not production catalog data."""

import threading

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import (
    ExperimentDescriptor,
    LimitSpec,
    OutputSpec,
    PrintedPages,
    SeedPolicy,
    SourceReference,
)
from utm_lab.contracts.diagnostics import CheckDeclaration, CheckEvidence
from utm_lab.contracts.parameters import ParameterSpec
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.requests import PreflightReport, RunRequest
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.execution.coordinator import Coordinator
from utm_lab.execution.memory import InMemoryStorage
from utm_lab.execution.ports import HandlerResult
from utm_lab.execution.provenance import ModeAProvenance

EXPERIMENT_ID = "synth.echo"


class ManualClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.stamp = "2026-12-11T00:00:00Z"

    def monotonic(self) -> float:
        return self.now

    def timestamp(self) -> str:
        return self.stamp


class ScriptedRuntime:
    def __init__(self) -> None:
        self.acquire_count = 0
        self.release_count = 0
        self.quarantine_count = 0
        self.cleanup_count = 0
        self.preflight_status = "ready"
        self.authorized = True
        self.cleanup_ok = True
        self.quiescent = True
        self.leases: list[str] = []
        self.quarantined: list[str] = []
        self.released: list[str] = []
        self.entered = threading.Event()
        self.release_gate = threading.Event()
        self.block = False
        self.block_quiescence = False
        self.quiescence_entered = threading.Event()
        self.quiescence_release = threading.Event()

    def preflight(self, request: object) -> PreflightReport:
        if self.block:
            self.entered.set()
            self.release_gate.wait()
        return PreflightReport(
            request_digest=request.request_digest,  # type: ignore[attr-defined]
            status=self.preflight_status,  # type: ignore[arg-type]
            authorization_checks=("mode_a",),
        )

    def authorize(self, request: object) -> bool:
        del request
        return self.authorized

    def acquire(self, run_id: str) -> str:
        del run_id
        self.acquire_count += 1
        lease_id = f"lease-{self.acquire_count}"
        self.leases.append(lease_id)
        return lease_id

    def release(self, lease_id: str) -> None:
        if lease_id in self.quarantined:
            raise RuntimeError("quarantined lease cannot be released")
        self.release_count += 1
        self.released.append(lease_id)

    def quarantine(self, lease_id: str) -> None:
        self.quarantine_count += 1
        self.quarantined.append(lease_id)

    def confirm_quiescence(self, run_id: str) -> bool:
        del run_id
        if self.block_quiescence:
            self.quiescence_entered.set()
            self.quiescence_release.wait()
        return self.quiescent

    def cleanup(self, run_id: str) -> bool:
        del run_id
        self.cleanup_count += 1
        return self.cleanup_ok


class EchoHandler:
    def __init__(self) -> None:
        self.calls = 0
        self.entered = threading.Event()
        self.release_gate = threading.Event()
        self.block = False
        self.explode = False
        self.outputs: tuple[OutputValue, ...] | None = None
        self.checks: tuple[CheckEvidence, ...] | None = None
        self.clock: ManualClock | None = None
        self.advance_to: float | None = None

    def execute(self, context: object) -> HandlerResult:
        self.calls += 1
        if self.block:
            self.entered.set()
            self.release_gate.wait()
        if self.clock is not None and self.advance_to is not None:
            self.clock.now = self.advance_to
        if self.explode:
            raise RuntimeError("resources/knowledge/Chapter_01.md secret")
        outputs = self.outputs if self.outputs is not None else (_output(1),)
        checks = self.checks if self.checks is not None else (_passed(),)
        return HandlerResult(outputs=outputs, checks=checks)


class FailingStorage:
    def __init__(self) -> None:
        self.published: dict[str, bytes] = {}
        self.fail = True
        self.attempts = 0

    def publish(self, storage_key: str, content: bytes) -> None:
        self.attempts += 1
        if self.fail:
            self.staged = content
            raise OSError("injected publication failure")
        self.published[storage_key] = bytes(content)

    def read(self, storage_key: str) -> bytes | None:
        return self.published.get(storage_key)


def synthetic_experiment(**limit_overrides: int) -> ExperimentDescriptor:
    inline_limit = int(limit_overrides.get("max_inline_result_bytes", 100_000))
    product_cap = int(limit_overrides.get("max_parameter_product", 1_000))
    return ExperimentDescriptor(
        experiment_id=EXPERIMENT_ID,
        experiment_version="0.1.0",
        contract_schema_version="0.1.0",
        primary_unit_id="Chapter_01",
        title="Synthetic echo",
        question="Does the coordinator commit a synthetic handler result?",
        explanation="Test fixture only. This is not the Chapter 1 estimator.",
        source_refs=(
            SourceReference(
                unit_id="Chapter_01",
                printed_pages=PrintedPages(start=1, end=16),
                section_label="Synthetic echo",
                source_revision="V15",
                implementation_class="supplementary",
            ),
        ),
        supported_modes=("A",),
        parameter_specs=(
            ParameterSpec(
                key="value",
                type="int",
                has_default=True,
                default=1,
                required=True,
                nullable=False,
                minimum=1,
                maximum=10_000,
                description="Synthetic integer.",
                validation_rule_ids=("strict_positive_int",),
            ),
        ),
        output_specs=(
            OutputSpec(
                output_id="echo",
                kind="scalar",
                required=True,
                value_type="int",
                unit="count",
                evidence_kind="synthetic_observation",
                description="Synthetic echo output.",
            ),
        ),
        limits=LimitSpec(
            max_parameter_product=product_cap,
            product_parameter_keys=("value",),
            max_wall_time_seconds=1.0,
            max_inline_result_bytes=inline_limit,
        ),
        seed_policy=SeedPolicy(
            policy_id="not_applicable",
            applicable=False,
            description="No random stream.",
        ),
        relevant_checks=(
            CheckDeclaration(
                check_id="synth.required",
                revision="0.1.0",
                scope="per_run",
                mandatory=True,
            ),
        ),
        availability="available",
        fixture_id="synth.echo.fixture",
        fixture_revision="0.1.0",
    )


def request(action_id: str = "action-1", **overrides: int) -> RunRequest:
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=EXPERIMENT_ID,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=dict(overrides),
    )


def world(
    handler: EchoHandler | None = None,
    runtime: ScriptedRuntime | None = None,
    clock: ManualClock | None = None,
    storage: object | None = None,
    experiment: ExperimentDescriptor | None = None,
    **coordinator_kwargs: int,
) -> tuple[Coordinator, EchoHandler, ScriptedRuntime, ManualClock]:
    chosen_handler = handler or EchoHandler()
    chosen_runtime = runtime or ScriptedRuntime()
    chosen_clock = clock or ManualClock()
    chosen_experiment = experiment or synthetic_experiment()
    coordinator = Coordinator(
        catalog=load_catalog(),
        registry={EXPERIMENT_ID: (chosen_experiment, chosen_handler)},
        runtime=chosen_runtime,
        clock=chosen_clock,
        storage=storage or InMemoryStorage(),
        provenance=ModeAProvenance(),
        **coordinator_kwargs,
    )
    return coordinator, chosen_handler, chosen_runtime, chosen_clock


def _output(value: int) -> OutputValue:
    return OutputValue(output_id="echo", scalar=ScalarValue(state="finite", value=value, unit="count"))


def _passed() -> CheckEvidence:
    return CheckEvidence(
        check_id="synth.required",
        revision="0.1.0",
        scope="per_run",
        status="pass",
        mandatory=True,
    )


def check(status: str, *, mandatory: bool = True) -> CheckEvidence:
    return CheckEvidence(
        check_id="synth.required",
        revision="0.1.0",
        scope="per_run",
        status=status,  # type: ignore[arg-type]
        mandatory=mandatory,
        reason=None if status == "pass" else "synthetic truthful status",
    )
