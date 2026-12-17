"""Builders for synthetic contract objects."""

from utm_lab.catalog.loader import Catalog, load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.records import (
    OutputValue,
    Provenance,
    ResultEnvelope,
    validate_result_envelope,
)
from utm_lab.contracts.requests import ResolvedRequest, build_resolved_request
from utm_lab.contracts.scalars import ScalarValue

_DEFAULTS = {
    "layers": 12,
    "kv_heads": 4,
    "head_dim": 64,
    "batch": 1,
    "cached_tokens": 512,
    "bytes_per_element": 2,
}


def catalog() -> Catalog:
    return load_catalog()


def experiment() -> ExperimentDescriptor:
    return catalog().experiments[0]


def defaults() -> dict[str, int]:
    return dict(_DEFAULTS)


def resolved_request(raw: dict[str, object] | None = None, *, run_id: str = "run-synthetic", action_id: str = "action-synthetic", preset_id: str | None = None) -> ResolvedRequest:
    return build_resolved_request(
        experiment(),
        {} if raw is None else raw,
        run_id=run_id,
        action_id=action_id,
        mode="A",
        preset_id=preset_id,
    )


def provenance_for(request: ResolvedRequest) -> Provenance:
    current = experiment()
    return Provenance(
        contract_schema_version="0.1.0",
        experiment_id=request.experiment_id,
        experiment_version=request.experiment_version,
        implementation_class="supplementary",
        source_refs=current.source_refs,
        resolved_inputs_digest=request.request_digest,
        fixture_id=request.fixture_id,
        fixture_revision=request.fixture_revision,
        fixture_hash=request.request_digest,
        seed_policy=request.seed_policy,
        dependency_profile="headless",
        backend=None,
        device=None,
        dtype=None,
        model_applicable=False,
        evidence_scope="synthetic_contract_fixture",
        limitations=("Synthetic fixture only.",),
    )


def scalar_output(output_id: str, value: float, unit: str) -> OutputValue:
    return OutputValue(output_id=output_id, scalar=ScalarValue(state="finite", value=value, unit=unit))


def required_outputs() -> tuple[OutputValue, ...]:
    return (
        scalar_output("kv_cache_bytes", 1, "bytes"),
        scalar_output("kv_cache_mib", 1.0, "MiB"),
    )


def check(
    *,
    status: str = "pass",
    mandatory: bool = True,
    scope: str = "per_run",
    check_id: str = "ch01.required_outputs",
    reason: str | None = None,
) -> CheckEvidence:
    return CheckEvidence(
        check_id=check_id,
        revision="0.1.0",
        scope=scope,
        status=status,
        mandatory=mandatory,
        reason=reason,
        expected_summary="declared outputs present",
        actual_summary=status,
    )


def envelope(
    request: ResolvedRequest,
    *,
    terminal_state: str = "succeeded",
    outputs: tuple[OutputValue, ...] | None = None,
    checks: tuple[CheckEvidence, ...] | None = None,
) -> ResultEnvelope:
    return ResultEnvelope(
        contract_schema_version="0.1.0",
        run_id=request.run_id,
        request_digest=request.request_digest,
        experiment_id=request.experiment_id,
        experiment_version=request.experiment_version,
        terminal_state=terminal_state,
        provenance=provenance_for(request),
        outputs=required_outputs() if outputs is None else outputs,
        checks=(check(),) if checks is None else checks,
    )


def assert_envelope(result: ResultEnvelope) -> None:
    validate_result_envelope(result, experiment())
