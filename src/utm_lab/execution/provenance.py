"""Mode A provenance. Model fields stay not applicable."""

from typing import Literal

from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.records import Provenance
from utm_lab.contracts.requests import ResolvedRequest


class ModeAProvenance:
    def __init__(
        self,
        dependency_profile: str = "headless",
        *,
        evidence_scope: str = "synthetic_mode_a",
        limitations: tuple[str, ...] = (
            "Synthetic handler result, not a measured scientific outcome.",
        ),
        implementation_class: Literal["source_derived", "adapted", "supplementary"] = "supplementary",
    ) -> None:
        self._dependency_profile = dependency_profile
        self._evidence_scope = evidence_scope
        self._limitations = limitations
        self._implementation_class = implementation_class

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        return Provenance(
            contract_schema_version=request.contract_schema_version,
            experiment_id=request.experiment_id,
            experiment_version=request.experiment_version,
            implementation_class=self._implementation_class,
            source_refs=experiment.source_refs,
            resolved_inputs_digest=request.request_digest,
            fixture_id=request.fixture_id,
            fixture_revision=request.fixture_revision,
            fixture_hash=request.request_digest,
            seed_policy=request.seed_policy,
            dependency_profile=self._dependency_profile,
            backend=request.backend,
            device=request.device,
            dtype=request.dtype,
            model_applicable=False,
            evidence_scope=self._evidence_scope,
            limitations=self._limitations,
        )
