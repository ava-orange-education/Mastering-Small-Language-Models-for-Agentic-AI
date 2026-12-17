"""E04 requests and E05 capability and preflight data."""

import hashlib
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    model_validator,
)

from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.diagnostics import Diagnostic, require_known_schema
from utm_lab.contracts.errors import ContractViolation, invalid
from utm_lab.contracts.parameters import (
    ModeName,
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.serialize import canonical_json
from utm_lab.contracts.text import assert_public_text
from utm_lab.contracts.units import (
    ACCEPTANCE_EXPERIMENT_ID,
    ADHERENCE_EXPERIMENT_ID,
    AFFINE_EXPERIMENT_ID,
    AGGREGATION_EXPERIMENT_ID,
    ARITHMETIC_EXPERIMENT_ID,
    ATTENTION_EXPERIMENT_ID,
    AUTHORITY_EXPERIMENT_ID,
    BATCH_EXPERIMENT_ID,
    BOUNDED_EXPERIMENT_ID,
    BUCKET_EXPERIMENT_ID,
    CACHE_EXPERIMENT_ID,
    CANARY_EXPERIMENT_ID,
    CAPABILITY_EXPERIMENT_ID,
    CASCADE_EXPERIMENT_ID,
    CATEGORICAL_EXPERIMENT_ID,
    CELL_EXPERIMENT_ID,
    CHAIN_EXPERIMENT_ID,
    CHAPTER1_EXPERIMENT_ID,
    CHAPTER1_PARAMETER_KEYS,
    CHECKPOINT_EXPERIMENT_ID,
    CIRCUIT_BREAKER_EXPERIMENT_ID,
    COMPOSITE_EXPERIMENT_ID,
    CONSISTENCY_EXPERIMENT_ID,
    COSINE_EXPERIMENT_ID,
    DISCOUNT_EXPERIMENT_ID,
    DISPATCH_EXPERIMENT_ID,
    DISTILLATION_EXPERIMENT_ID,
    DPO_EXPERIMENT_ID,
    EPISODE_SUCCESS_EXPERIMENT_ID,
    ETL_EXPERIMENT_ID,
    FACTORIZATION_EXPERIMENT_ID,
    FEATURE_EXPERIMENT_ID,
    FEEDBACK_EXPERIMENT_ID,
    FFN_EXPERIMENT_ID,
    FIXED_COMPUTE_EXPERIMENT_ID,
    FUSION_EXPERIMENT_ID,
    GATED_EXPERIMENT_ID,
    GATEWAY_EXPERIMENT_ID,
    GQA_EXPERIMENT_ID,
    HARDWARE_EXPERIMENT_ID,
    IMAGE_EXPERIMENT_ID,
    INDUCTION_EXPERIMENT_ID,
    INFORMATION_EXPERIMENT_ID,
    JOINT_EXPERIMENT_ID,
    KV_PARITY_EXPERIMENT_ID,
    LATENCY_BUDGET_EXPERIMENT_ID,
    LATENCY_EXPERIMENT_ID,
    LATENCY_SUMMARY_EXPERIMENT_ID,
    LAYER_EXPERIMENT_ID,
    LEDGER_EXPERIMENT_ID,
    LINEAGE_EXPERIMENT_ID,
    LINEAR_EXPERIMENT_ID,
    LORA_EXPERIMENT_ID,
    MANIFEST_EXPERIMENT_ID,
    MAPPING_EXPERIMENT_ID,
    MASKED_EXPERIMENT_ID,
    MEMORY_EXPERIMENT_ID,
    MINHASH_EXPERIMENT_ID,
    MOCK_EXPERIMENT_ID,
    MOMENTS_EXPERIMENT_ID,
    MULTI_HEAD_EXPERIMENT_ID,
    NLL_EXPERIMENT_ID,
    NORMALIZATION_EXPERIMENT_ID,
    PACKED_EXPERIMENT_ID,
    PENALIZED_EXPERIMENT_ID,
    PLANNER_EXPERIMENT_ID,
    PREFIX_EXPERIMENT_ID,
    PRODUCT_EXPERIMENT_ID,
    PROJECTED_EXPERIMENT_ID,
    PROJECTION_EXPERIMENT_ID,
    PROXY_EXPERIMENT_ID,
    RECOVERY_EXPERIMENT_ID,
    REDACTED_EXPERIMENT_ID,
    REPAIR_EXPERIMENT_ID,
    RETRAIN_EXPERIMENT_ID,
    RETRIEVAL_EXPERIMENT_ID,
    RISK_EXPERIMENT_ID,
    ROPE_EXPERIMENT_ID,
    ROTATION_EXPERIMENT_ID,
    ROUTE_EXPERIMENT_ID,
    SCHEDULE_EXPERIMENT_ID,
    SCOPED_EXPERIMENT_ID,
    SELECTION_EXPERIMENT_ID,
    SETS_EXPERIMENT_ID,
    SLICE_EXPERIMENT_ID,
    SNAPSHOT_EXPERIMENT_ID,
    SOFTMAX_EXPERIMENT_ID,
    SOURCE_MIXTURE_EXPERIMENT_ID,
    STAGE_EXPERIMENT_ID,
    STORAGE_EXPERIMENT_ID,
    STREAM_EXPERIMENT_ID,
    SYMMETRIC_EXPERIMENT_ID,
    THROUGHPUT_EXPERIMENT_ID,
    TICKET_EXPERIMENT_ID,
    UTF8_EXPERIMENT_ID,
    UTILITY_EXPERIMENT_ID,
    VALIDATION_EXPERIMENT_ID,
    VECTOR_EXPERIMENT_ID,
    VIOLATION_EXPERIMENT_ID,
    WEIGHT_EXPERIMENT_ID,
    WEIGHTED_EXPERIMENT_ID,
    WINDOW_EXPERIMENT_ID,
    WORKER_EXPERIMENT_ID,
    WORKFLOW_EXPERIMENT_ID,
)

CapabilityStatus = Literal["available", "unavailable", "unqualified"]
PreflightStatus = Literal["ready", "rejected", "unsupported"]


class ModelIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    applicable: StrictBool
    model_id: StrictStr | None = None
    revision: StrictStr | None = None
    tokenizer_id: StrictStr | None = None
    adapter_id: StrictStr | None = None
    quantization: StrictStr | None = None

    @model_validator(mode="after")
    def absent_models_stay_blank(self) -> "ModelIdentity":
        fields = (
            self.model_id,
            self.revision,
            self.tokenizer_id,
            self.adapter_id,
            self.quantization,
        )
        if not self.applicable and any(field is not None for field in fields):
            raise ValueError("mode without a model cannot carry model identity")
        if self.applicable and self.model_id is None:
            raise ValueError("an applicable model requires an id")
        for field in fields:
            if field is not None:
                assert_public_text(field, "model identity")
        return self


class EffectiveBudgets(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_parameter_product: StrictInt
    max_wall_time_seconds: float
    max_inline_result_bytes: StrictInt


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_id: Literal["utm.contracts"] = "utm.contracts"
    contract_schema_version: StrictStr
    action_id: StrictStr
    experiment_id: StrictStr
    experiment_version: StrictStr
    mode: ModeName
    parameter_overrides: dict[str, Any] = Field(default_factory=dict)
    preset_id: StrictStr | None = None
    backend: StrictStr | None = None
    device: StrictStr | None = None
    dtype: StrictStr | None = None
    seed: StrictInt | None = None

    @model_validator(mode="after")
    def known_request(self) -> "RunRequest":
        require_known_schema(self.contract_schema_version)
        assert_public_text(self.action_id, "action_id")
        return self


class ResolvedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_id: Literal["utm.contracts"] = "utm.contracts"
    contract_schema_version: StrictStr
    run_id: StrictStr
    experiment_id: StrictStr
    experiment_version: StrictStr
    mode: ModeName
    parameters: dict[str, Any]
    backend: StrictStr | None
    device: StrictStr | None
    dtype: StrictStr | None
    seed_policy: StrictStr
    fixture_id: StrictStr
    fixture_revision: StrictStr
    model_identity: ModelIdentity
    budgets: EffectiveBudgets
    assumptions: tuple[str, ...]
    request_digest: StrictStr

    @model_validator(mode="after")
    def digest_matches_scientific_inputs(self) -> "ResolvedRequest":
        require_known_schema(self.contract_schema_version)
        assert_public_text(self.run_id, "run_id")
        if self.experiment_id == CHAPTER1_EXPERIMENT_ID:
            _require_chapter1_parameters(self.parameters)
        expected = scientific_digest(self.digest_body())
        if self.request_digest != expected:
            raise ValueError("request digest does not match the scientific inputs")
        return self

    def digest_body(self) -> dict[str, Any]:
        return {
            "assumptions": list(self.assumptions),
            "backend": self.backend,
            "budgets": self.budgets.model_dump(mode="json"),
            "contract_schema_version": self.contract_schema_version,
            "device": self.device,
            "dtype": self.dtype,
            "experiment_id": self.experiment_id,
            "experiment_version": self.experiment_version,
            "fixture_id": self.fixture_id,
            "fixture_revision": self.fixture_revision,
            "mode": self.mode,
            "model_identity": self.model_identity.model_dump(mode="json"),
            "parameters": self.parameters,
            "seed_policy": self.seed_policy,
        }


def scientific_digest(body: dict[str, Any]) -> str:
    encoded = canonical_json(body).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_resolved_request(
    experiment: ExperimentDescriptor,
    raw_parameters: dict[str, Any],
    *,
    run_id: str,
    action_id: str,
    mode: ModeName,
    preset_id: str | None = None,
    backend: str | None = None,
    device: str | None = None,
    dtype: str | None = None,
    seed: int | None = None,
) -> ResolvedRequest:
    """Resolve raw inputs once. The returned request does not execute the experiment."""
    if not action_id:
        raise ContractViolation("INVALID_PARAMETER", "action_id is required")
    if mode not in experiment.supported_modes:
        raise ContractViolation("CAPABILITY_UNAVAILABLE", "mode is not declared for this experiment")
    if seed is not None and not experiment.seed_policy.applicable:
        raise ContractViolation("INVALID_PARAMETER", "this experiment does not accept a seed")
    if experiment.availability == "planned":
        pass
    if experiment.experiment_id == WEIGHT_EXPERIMENT_ID:
        from utm_lab.estimates.weight_memory import resolve_weight_request

        experiment.preset_values(preset_id, mode)
        resolved = resolve_weight_request(experiment, raw_parameters)
    elif experiment.experiment_id == FIXED_COMPUTE_EXPERIMENT_ID:
        from utm_lab.estimates.fixed_compute import resolve_fixed_compute

        experiment.preset_values(preset_id, mode)
        resolved = resolve_fixed_compute(experiment, raw_parameters)
    elif experiment.experiment_id == LATENCY_EXPERIMENT_ID:
        from utm_lab.estimates.episode_latency import resolve_episode_latency

        experiment.preset_values(preset_id, mode)
        resolved = resolve_episode_latency(experiment, raw_parameters)
    elif experiment.experiment_id == CASCADE_EXPERIMENT_ID:
        from utm_lab.estimates.cascade_cost import resolve_cascade_cost

        experiment.preset_values(preset_id, mode)
        resolved = resolve_cascade_cost(experiment, raw_parameters)
    elif experiment.experiment_id == GQA_EXPERIMENT_ID:
        from utm_lab.estimates.gqa_swa import resolve_gqa_swa

        experiment.preset_values(preset_id, mode)
        resolved = resolve_gqa_swa(experiment, raw_parameters)
    elif experiment.experiment_id == ATTENTION_EXPERIMENT_ID:
        from utm_lab.estimates.causal_attention import resolve_causal_attention

        experiment.preset_values(preset_id, mode)
        resolved = resolve_causal_attention(experiment, raw_parameters)
    elif experiment.experiment_id == MULTI_HEAD_EXPERIMENT_ID:
        from utm_lab.estimates.multi_head_attention import resolve_multi_head_attention

        experiment.preset_values(preset_id, mode)
        resolved = resolve_multi_head_attention(experiment, raw_parameters)
    elif experiment.experiment_id == ROPE_EXPERIMENT_ID:
        from utm_lab.estimates.rope_geometry import resolve_rope_geometry

        experiment.preset_values(preset_id, mode)
        resolved = resolve_rope_geometry(experiment, raw_parameters)
    elif experiment.experiment_id == NORMALIZATION_EXPERIMENT_ID:
        from utm_lab.estimates.token_normalization import resolve_token_normalization

        experiment.preset_values(preset_id, mode)
        resolved = resolve_token_normalization(experiment, raw_parameters)
    elif experiment.experiment_id == FFN_EXPERIMENT_ID:
        from utm_lab.estimates.position_wise_ffn import resolve_position_wise_ffn

        experiment.preset_values(preset_id, mode)
        resolved = resolve_position_wise_ffn(experiment, raw_parameters)
    elif experiment.experiment_id == CELL_EXPERIMENT_ID:
        from utm_lab.estimates.transformer_cell import resolve_pre_norm_cell

        experiment.preset_values(preset_id, mode)
        resolved = resolve_pre_norm_cell(experiment, raw_parameters)
    elif experiment.experiment_id == KV_PARITY_EXPERIMENT_ID:
        from utm_lab.estimates.kv_cache_attention import resolve_kv_cache_attention

        experiment.preset_values(preset_id, mode)
        resolved = resolve_kv_cache_attention(experiment, raw_parameters)
    elif experiment.experiment_id == NLL_EXPERIMENT_ID:
        from utm_lab.estimates.causal_nll import resolve_causal_nll

        experiment.preset_values(preset_id, mode)
        resolved = resolve_causal_nll(experiment, raw_parameters)
    elif experiment.experiment_id == FEATURE_EXPERIMENT_ID:
        from utm_lab.estimates.feature_superposition import (
            resolve_feature_superposition,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_feature_superposition(experiment, raw_parameters)
    elif experiment.experiment_id == CHECKPOINT_EXPERIMENT_ID:
        from utm_lab.estimates.checkpoint_scoring import resolve_checkpoint_scoring

        experiment.preset_values(preset_id, mode)
        resolved = resolve_checkpoint_scoring(experiment, raw_parameters)
    elif experiment.experiment_id == INDUCTION_EXPERIMENT_ID:
        from utm_lab.estimates.induction_pattern import resolve_induction_pattern

        experiment.preset_values(preset_id, mode)
        resolved = resolve_induction_pattern(experiment, raw_parameters)
    elif experiment.experiment_id == UTF8_EXPERIMENT_ID:
        from utm_lab.estimates.utf8_byte_tokenizer import resolve_utf8_byte_tokenizer

        experiment.preset_values(preset_id, mode)
        resolved = resolve_utf8_byte_tokenizer(experiment, raw_parameters)
    elif experiment.experiment_id == MINHASH_EXPERIMENT_ID:
        from utm_lab.estimates.minhash_lsh import resolve_minhash_lsh

        experiment.preset_values(preset_id, mode)
        resolved = resolve_minhash_lsh(experiment, raw_parameters)
    elif experiment.experiment_id == SOURCE_MIXTURE_EXPERIMENT_ID:
        from utm_lab.estimates.source_mixture import resolve_source_mixture

        experiment.preset_values(preset_id, mode)
        resolved = resolve_source_mixture(experiment, raw_parameters)
    elif experiment.experiment_id == ARITHMETIC_EXPERIMENT_ID:
        from utm_lab.estimates.synthetic_arithmetic import resolve_synthetic_arithmetic

        experiment.preset_values(preset_id, mode)
        resolved = resolve_synthetic_arithmetic(experiment, raw_parameters)
    elif experiment.experiment_id == SCHEDULE_EXPERIMENT_ID:
        from utm_lab.estimates.learning_rate_schedule import (
            resolve_learning_rate_schedule,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_learning_rate_schedule(experiment, raw_parameters)
    elif experiment.experiment_id == PACKED_EXPERIMENT_ID:
        from utm_lab.estimates.packed_causal_sequences import (
            resolve_packed_causal_sequences,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_packed_causal_sequences(experiment, raw_parameters)
    elif experiment.experiment_id == DPO_EXPERIMENT_ID:
        from utm_lab.estimates.dpo_loss import (
            resolve_dpo_loss,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_dpo_loss(experiment, raw_parameters)
    elif experiment.experiment_id == AFFINE_EXPERIMENT_ID:
        from utm_lab.estimates.scalar_affine_quantization import (
            resolve_scalar_affine_quantization,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_scalar_affine_quantization(experiment, raw_parameters)
    elif experiment.experiment_id == SYMMETRIC_EXPERIMENT_ID:
        from utm_lab.estimates.symmetric_granularity import (
            resolve_symmetric_granularity,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_symmetric_granularity(experiment, raw_parameters)
    elif experiment.experiment_id == STORAGE_EXPERIMENT_ID:
        from utm_lab.estimates.grouped_quantization_storage import (
            resolve_grouped_quantization_storage,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_grouped_quantization_storage(experiment, raw_parameters)
    elif experiment.experiment_id == LAYER_EXPERIMENT_ID:
        from utm_lab.estimates.layer_reconstruction_error import (
            resolve_layer_reconstruction_error,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_layer_reconstruction_error(experiment, raw_parameters)
    elif experiment.experiment_id == LATENCY_SUMMARY_EXPERIMENT_ID:
        from utm_lab.estimates.supplied_latency_summary import (
            resolve_supplied_latency_summary,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_supplied_latency_summary(experiment, raw_parameters)
    elif experiment.experiment_id == DISTILLATION_EXPERIMENT_ID:
        from utm_lab.estimates.temperature_scaled_distillation import (
            resolve_temperature_scaled_distillation,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_temperature_scaled_distillation(experiment, raw_parameters)
    elif experiment.experiment_id == BUCKET_EXPERIMENT_ID:
        from utm_lab.estimates.topk_bucketed_kl import resolve_topk_bucketed_kl

        experiment.preset_values(preset_id, mode)
        resolved = resolve_topk_bucketed_kl(experiment, raw_parameters)
    elif experiment.experiment_id == PROJECTED_EXPERIMENT_ID:
        from utm_lab.estimates.projected_hidden_state_matching import (
            resolve_projected_hidden_state_matching,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_projected_hidden_state_matching(experiment, raw_parameters)
    elif experiment.experiment_id == LORA_EXPERIMENT_ID:
        from utm_lab.estimates.lora_forward_merge import resolve_lora_forward_merge

        experiment.preset_values(preset_id, mode)
        resolved = resolve_lora_forward_merge(experiment, raw_parameters)
    elif experiment.experiment_id == WEIGHTED_EXPERIMENT_ID:
        from utm_lab.estimates.weighted_lora_composition import (
            resolve_weighted_lora_composition,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_weighted_lora_composition(experiment, raw_parameters)
    elif experiment.experiment_id == CAPABILITY_EXPERIMENT_ID:
        from utm_lab.estimates.capability_retention_gates import (
            resolve_capability_retention,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_capability_retention(experiment, raw_parameters)
    elif experiment.experiment_id == MOCK_EXPERIMENT_ID:
        from utm_lab.estimates.mock_agent_loop import resolve_mock_agent_loop

        experiment.preset_values(preset_id, mode)
        resolved = resolve_mock_agent_loop(experiment, raw_parameters)
    elif experiment.experiment_id == BOUNDED_EXPERIMENT_ID:
        from utm_lab.estimates.bounded_retry_diagnostic import resolve_bounded_retry

        experiment.preset_values(preset_id, mode)
        resolved = resolve_bounded_retry(experiment, raw_parameters)
    elif experiment.experiment_id == PLANNER_EXPERIMENT_ID:
        from utm_lab.estimates.working_context_budget_planner import (
            resolve_working_context,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_working_context(experiment, raw_parameters)
    elif experiment.experiment_id == DISCOUNT_EXPERIMENT_ID:
        from utm_lab.estimates.discount_proposal_verification import (
            resolve_discount_proposal,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_discount_proposal(experiment, raw_parameters)
    elif experiment.experiment_id == GATED_EXPERIMENT_ID:
        from utm_lab.estimates.dependency_gated_tasks import (
            resolve_dependency_gated_tasks,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_dependency_gated_tasks(experiment, raw_parameters)
    elif experiment.experiment_id == MASKED_EXPERIMENT_ID:
        from utm_lab.estimates.masked_categorical_distribution import (
            resolve_masked_categorical,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_masked_categorical(experiment, raw_parameters)
    elif experiment.experiment_id == REPAIR_EXPERIMENT_ID:
        from utm_lab.estimates.bounded_proposal_repair import (
            resolve_bounded_proposal_repair,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_bounded_proposal_repair(experiment, raw_parameters)
    elif experiment.experiment_id == DISPATCH_EXPERIMENT_ID:
        from utm_lab.estimates.typed_tool_dispatch import resolve_typed_tool_dispatch

        experiment.preset_values(preset_id, mode)
        resolved = resolve_typed_tool_dispatch(experiment, raw_parameters)
    elif experiment.experiment_id == CHAIN_EXPERIMENT_ID:
        from utm_lab.estimates.verified_tool_chain import resolve_verified_tool_chain

        experiment.preset_values(preset_id, mode)
        resolved = resolve_verified_tool_chain(experiment, raw_parameters)
    elif experiment.experiment_id == RECOVERY_EXPERIMENT_ID:
        from utm_lab.estimates.timeout_recovery import resolve_timeout_recovery

        experiment.preset_values(preset_id, mode)
        resolved = resolve_timeout_recovery(experiment, raw_parameters)
    elif experiment.experiment_id == REDACTED_EXPERIMENT_ID:
        from utm_lab.estimates.redacted_tool_step_trace import (
            resolve_redacted_tool_step,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_redacted_tool_step(experiment, raw_parameters)
    elif experiment.experiment_id == WINDOW_EXPERIMENT_ID:
        from utm_lab.estimates.overlapping_token_windows import (
            resolve_overlapping_windows,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_overlapping_windows(experiment, raw_parameters)
    elif experiment.experiment_id == COSINE_EXPERIMENT_ID:
        from utm_lab.estimates.cosine_top_k_ranking import resolve_cosine_ranking

        experiment.preset_values(preset_id, mode)
        resolved = resolve_cosine_ranking(experiment, raw_parameters)
    elif experiment.experiment_id == FUSION_EXPERIMENT_ID:
        from utm_lab.estimates.reciprocal_rank_fusion import (
            resolve_reciprocal_rank_fusion,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_reciprocal_rank_fusion(experiment, raw_parameters)
    elif experiment.experiment_id == PREFIX_EXPERIMENT_ID:
        from utm_lab.estimates.prefix_context_packing import resolve_prefix_packing

        experiment.preset_values(preset_id, mode)
        resolved = resolve_prefix_packing(experiment, raw_parameters)
    elif experiment.experiment_id == SCOPED_EXPERIMENT_ID:
        from utm_lab.estimates.scoped_memory_read import resolve_scoped_memory

        experiment.preset_values(preset_id, mode)
        resolved = resolve_scoped_memory(experiment, raw_parameters)
    elif experiment.experiment_id == LATENCY_BUDGET_EXPERIMENT_ID:
        from utm_lab.estimates.latency_budget_critical_path import (
            resolve_latency_budget,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_latency_budget(experiment, raw_parameters)
    elif experiment.experiment_id == CACHE_EXPERIMENT_ID:
        from utm_lab.estimates.cache_latency_budget import resolve_cache_latency

        experiment.preset_values(preset_id, mode)
        resolved = resolve_cache_latency(experiment, raw_parameters)
    elif experiment.experiment_id == WORKER_EXPERIMENT_ID:
        from utm_lab.estimates.worker_capacity_sizing import resolve_worker_capacity

        experiment.preset_values(preset_id, mode)
        resolved = resolve_worker_capacity(experiment, raw_parameters)
    elif experiment.experiment_id == CIRCUIT_BREAKER_EXPERIMENT_ID:
        from utm_lab.estimates.circuit_breaker_simulation import (
            resolve_circuit_breaker,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_circuit_breaker(experiment, raw_parameters)
    elif experiment.experiment_id == GATEWAY_EXPERIMENT_ID:
        from utm_lab.estimates.gateway_route_admission import resolve_gateway_route

        experiment.preset_values(preset_id, mode)
        resolved = resolve_gateway_route(experiment, raw_parameters)
    elif experiment.experiment_id == MANIFEST_EXPERIMENT_ID:
        from utm_lab.estimates.release_manifest_fingerprint import (
            resolve_release_manifest,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_release_manifest(experiment, raw_parameters)
    elif experiment.experiment_id == LINEAGE_EXPERIMENT_ID:
        from utm_lab.estimates.registry_lineage import resolve_registry_lineage

        experiment.preset_values(preset_id, mode)
        resolved = resolve_registry_lineage(experiment, raw_parameters)
    elif experiment.experiment_id == SNAPSHOT_EXPERIMENT_ID:
        from utm_lab.estimates.dataset_snapshot_validation import (
            resolve_dataset_snapshot,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_dataset_snapshot(experiment, raw_parameters)
    elif experiment.experiment_id == RETRAIN_EXPERIMENT_ID:
        from utm_lab.estimates.retraining_review_trigger import (
            resolve_retraining_review,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_retraining_review(experiment, raw_parameters)
    elif experiment.experiment_id == ACCEPTANCE_EXPERIMENT_ID:
        from utm_lab.estimates.release_acceptance_gate import resolve_release_acceptance

        experiment.preset_values(preset_id, mode)
        resolved = resolve_release_acceptance(experiment, raw_parameters)
    elif experiment.experiment_id == CANARY_EXPERIMENT_ID:
        from utm_lab.estimates.canary_promotion_simulation import (
            resolve_canary_promotion,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_canary_promotion(experiment, raw_parameters)
    elif experiment.experiment_id == FEEDBACK_EXPERIMENT_ID:
        from utm_lab.estimates.feedback_coverage_drift import resolve_feedback_coverage

        experiment.preset_values(preset_id, mode)
        resolved = resolve_feedback_coverage(experiment, raw_parameters)
    elif experiment.experiment_id == STREAM_EXPERIMENT_ID:
        from utm_lab.estimates.synthetic_stream_metrics import resolve_synthetic_stream

        experiment.preset_values(preset_id, mode)
        resolved = resolve_synthetic_stream(experiment, raw_parameters)
    elif experiment.experiment_id == THROUGHPUT_EXPERIMENT_ID:
        from utm_lab.estimates.windowed_token_throughput import (
            resolve_windowed_throughput,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_windowed_throughput(experiment, raw_parameters)
    elif experiment.experiment_id == MEMORY_EXPERIMENT_ID:
        from utm_lab.estimates.memory_domain_capacity import resolve_memory_domain

        experiment.preset_values(preset_id, mode)
        resolved = resolve_memory_domain(experiment, raw_parameters)
    elif experiment.experiment_id == BATCH_EXPERIMENT_ID:
        from utm_lab.estimates.continuous_batching_simulation import (
            resolve_continuous_batching,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_continuous_batching(experiment, raw_parameters)
    elif experiment.experiment_id == TICKET_EXPERIMENT_ID:
        from utm_lab.estimates.ticket_action_review_gate import resolve_ticket_action

        experiment.preset_values(preset_id, mode)
        resolved = resolve_ticket_action(experiment, raw_parameters)
    elif experiment.experiment_id == RISK_EXPERIMENT_ID:
        from utm_lab.estimates.expected_additive_risk import resolve_expected_risk

        experiment.preset_values(preset_id, mode)
        resolved = resolve_expected_risk(experiment, raw_parameters)
    elif experiment.experiment_id == VIOLATION_EXPERIMENT_ID:
        from utm_lab.estimates.schema_violation_rate import resolve_schema_violation

        experiment.preset_values(preset_id, mode)
        resolved = resolve_schema_violation(experiment, raw_parameters)
    elif experiment.experiment_id == SLICE_EXPERIMENT_ID:
        from utm_lab.estimates.slice_error_rate_comparison import (
            resolve_slice_error_rates,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_slice_error_rates(experiment, raw_parameters)
    elif experiment.experiment_id == AUTHORITY_EXPERIMENT_ID:
        from utm_lab.estimates.context_authority_gate import resolve_context_authority

        experiment.preset_values(preset_id, mode)
        resolved = resolve_context_authority(experiment, raw_parameters)
    elif experiment.experiment_id == STAGE_EXPERIMENT_ID:
        from utm_lab.estimates.independent_stage_reliability import (
            resolve_stage_reliability,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_stage_reliability(experiment, raw_parameters)
    elif experiment.experiment_id == SELECTION_EXPERIMENT_ID:
        from utm_lab.estimates.constrained_policy_selection import (
            resolve_policy_selection,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_policy_selection(experiment, raw_parameters)
    elif experiment.experiment_id == WORKFLOW_EXPERIMENT_ID:
        from utm_lab.estimates.bounded_workflow_simulation import (
            resolve_bounded_workflow,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_bounded_workflow(experiment, raw_parameters)
    elif experiment.experiment_id == ETL_EXPERIMENT_ID:
        from utm_lab.estimates.staged_etl_simulation import resolve_staged_etl

        experiment.preset_values(preset_id, mode)
        resolved = resolve_staged_etl(experiment, raw_parameters)
    elif experiment.experiment_id == COMPOSITE_EXPERIMENT_ID:
        from utm_lab.estimates.gated_e2e_composite_score import (
            resolve_composite_score,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_composite_score(experiment, raw_parameters)
    elif experiment.experiment_id == ADHERENCE_EXPERIMENT_ID:
        from utm_lab.estimates.plan_adherence import resolve_plan_adherence

        experiment.preset_values(preset_id, mode)
        resolved = resolve_plan_adherence(experiment, raw_parameters)
    elif experiment.experiment_id == RETRIEVAL_EXPERIMENT_ID:
        from utm_lab.estimates.retrieval_ranking_metrics import (
            resolve_ranking_metrics,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_ranking_metrics(experiment, raw_parameters)
    elif experiment.experiment_id == CONSISTENCY_EXPERIMENT_ID:
        from utm_lab.estimates.repeated_run_consistency import resolve_run_consistency

        experiment.preset_values(preset_id, mode)
        resolved = resolve_run_consistency(experiment, raw_parameters)
    elif experiment.experiment_id == EPISODE_SUCCESS_EXPERIMENT_ID:
        from utm_lab.estimates.weighted_episode_success import resolve_episode_success

        experiment.preset_values(preset_id, mode)
        resolved = resolve_episode_success(experiment, raw_parameters)
    elif experiment.experiment_id == PENALIZED_EXPERIMENT_ID:
        from utm_lab.estimates.latency_penalized_episode_score import (
            resolve_penalized_score,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_penalized_score(experiment, raw_parameters)
    elif experiment.experiment_id == UTILITY_EXPERIMENT_ID:
        from utm_lab.estimates.utility_per_joule import resolve_utility_per_joule

        experiment.preset_values(preset_id, mode)
        resolved = resolve_utility_per_joule(experiment, raw_parameters)
    elif experiment.experiment_id == ROUTE_EXPERIMENT_ID:
        from utm_lab.estimates.constrained_route_selection import (
            resolve_route_selection,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_route_selection(experiment, raw_parameters)
    elif experiment.experiment_id == VALIDATION_EXPERIMENT_ID:
        from utm_lab.estimates.bounded_proposal_validation import (
            resolve_proposal_validation,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_proposal_validation(experiment, raw_parameters)
    elif experiment.experiment_id == PROXY_EXPERIMENT_ID:
        from utm_lab.estimates.team_latency_proxy import resolve_team_latency

        experiment.preset_values(preset_id, mode)
        resolved = resolve_team_latency(experiment, raw_parameters)
    elif experiment.experiment_id == HARDWARE_EXPERIMENT_ID:
        from utm_lab.estimates.hardware_cost_tradeoff import (
            resolve_hardware_tradeoff,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_hardware_tradeoff(experiment, raw_parameters)
    elif experiment.experiment_id == MAPPING_EXPERIMENT_ID:
        from utm_lab.estimates.finite_mapping_properties import (
            resolve_finite_mapping,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_finite_mapping(experiment, raw_parameters)
    elif experiment.experiment_id == SETS_EXPERIMENT_ID:
        from utm_lab.estimates.finite_set_operations import resolve_finite_sets

        experiment.preset_values(preset_id, mode)
        resolved = resolve_finite_sets(experiment, raw_parameters)
    elif experiment.experiment_id == VECTOR_EXPERIMENT_ID:
        from utm_lab.estimates.vector_distance_and_angle import (
            resolve_vector_distance,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_vector_distance(experiment, raw_parameters)
    elif experiment.experiment_id == ROTATION_EXPERIMENT_ID:
        from utm_lab.estimates.planar_rotation_equivalence import (
            resolve_planar_rotation,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_planar_rotation(experiment, raw_parameters)
    elif experiment.experiment_id == AGGREGATION_EXPERIMENT_ID:
        from utm_lab.estimates.finite_indexed_aggregation import (
            resolve_indexed_aggregation,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_indexed_aggregation(experiment, raw_parameters)
    elif experiment.experiment_id == PRODUCT_EXPERIMENT_ID:
        from utm_lab.estimates.rectangular_matrix_product import (
            resolve_rectangular_product,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_rectangular_product(experiment, raw_parameters)
    elif experiment.experiment_id == LINEAR_EXPERIMENT_ID:
        from utm_lab.estimates.linear_map_basis_and_probes import (
            resolve_linear_map,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_linear_map(experiment, raw_parameters)
    elif experiment.experiment_id == IMAGE_EXPERIMENT_ID:
        from utm_lab.estimates.linear_map_image_and_kernel import (
            resolve_image_kernel,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_image_kernel(experiment, raw_parameters)
    elif experiment.experiment_id == PROJECTION_EXPERIMENT_ID:
        from utm_lab.estimates.vector_projection_and_residual import (
            resolve_vector_projection,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_vector_projection(experiment, raw_parameters)
    elif experiment.experiment_id == LEDGER_EXPERIMENT_ID:
        from utm_lab.estimates.qkv_projection_shape_ledger import (
            resolve_qkv_ledger,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_qkv_ledger(experiment, raw_parameters)
    elif experiment.experiment_id == CATEGORICAL_EXPERIMENT_ID:
        from utm_lab.estimates.categorical_distribution_and_event_mass import (
            resolve_categorical_mass,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_categorical_mass(experiment, raw_parameters)
    elif experiment.experiment_id == JOINT_EXPERIMENT_ID:
        from utm_lab.estimates.joint_marginal_and_conditional_mass import (
            resolve_joint_mass,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_joint_mass(experiment, raw_parameters)
    elif experiment.experiment_id == MOMENTS_EXPERIMENT_ID:
        from utm_lab.estimates.population_and_weighted_moments import (
            resolve_population_moments,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_population_moments(experiment, raw_parameters)
    elif experiment.experiment_id == INFORMATION_EXPERIMENT_ID:
        from utm_lab.estimates.categorical_information_measures import (
            resolve_information_measures,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_information_measures(experiment, raw_parameters)
    elif experiment.experiment_id == SOFTMAX_EXPERIMENT_ID:
        from utm_lab.estimates.temperature_softmax_and_greedy import (
            resolve_temperature_softmax,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_temperature_softmax(experiment, raw_parameters)
    elif experiment.experiment_id == FACTORIZATION_EXPERIMENT_ID:
        from utm_lab.estimates.autoregressive_sequence_factorization import (
            resolve_sequence_factorization,
        )

        experiment.preset_values(preset_id, mode)
        resolved = resolve_sequence_factorization(experiment, raw_parameters)
    else:
        resolved = resolve_parameters(
            experiment.parameter_specs,
            raw_parameters,
            mode=mode,
            preset_values=experiment.preset_values(preset_id, mode),
            max_parameter_product=experiment.limits.max_parameter_product,
            product_parameter_keys=experiment.limits.product_parameter_keys,
        )
        resolved = validate_resolved_parameters(
            experiment.parameter_specs,
            resolved,
            mode=mode,
            max_parameter_product=experiment.limits.max_parameter_product,
            product_parameter_keys=experiment.limits.product_parameter_keys,
        )
    model_identity = ModelIdentity(applicable=False)
    budgets = EffectiveBudgets(
        max_parameter_product=experiment.limits.max_parameter_product,
        max_wall_time_seconds=experiment.limits.max_wall_time_seconds,
        max_inline_result_bytes=experiment.limits.max_inline_result_bytes,
    )
    draft = {
        "contract_schema_version": experiment.contract_schema_version,
        "run_id": run_id,
        "experiment_id": experiment.experiment_id,
        "experiment_version": experiment.experiment_version,
        "mode": mode,
        "parameters": resolved,
        "backend": backend,
        "device": device,
        "dtype": dtype,
        "seed_policy": experiment.seed_policy.policy_id,
        "fixture_id": experiment.fixture_id,
        "fixture_revision": experiment.fixture_revision,
        "model_identity": model_identity,
        "budgets": budgets,
        "assumptions": experiment.assumptions,
    }
    body = ResolvedRequest.model_construct(**draft, request_digest="").digest_body()
    return ResolvedRequest(**draft, request_digest=scientific_digest(body))


def _require_chapter1_parameters(parameters: dict[str, Any]) -> None:
    for key in CHAPTER1_PARAMETER_KEYS:
        value = parameters.get(key, None)
        if key not in parameters or value is None or type(value) is not int:
            raise ValueError(f"resolved Chapter 1 inputs must include integer {key}")


class CapabilityReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    capability_id: StrictStr
    status: CapabilityStatus
    reason: StrictStr
    prerequisites: tuple[str, ...] = ()
    evidence_scope: StrictStr
    target_runtime: StrictStr
    observed_at: StrictStr

    @model_validator(mode="after")
    def public_reason(self) -> "CapabilityReport":
        assert_public_text(self.reason, "capability reason")
        assert_public_text(self.observed_at, "observed_at")
        return self


class ResourceEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: StrictStr
    value: StrictInt | float
    unit: StrictStr
    assumptions: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def reject_bool_estimate(cls, data: object) -> object:
        if isinstance(data, dict) and isinstance(data.get("value"), bool):
            invalid("an estimate cannot be a bool")
        return data

    @model_validator(mode="after")
    def public_estimate(self) -> "ResourceEstimate":
        assert_public_text(self.name, "estimate name")
        assert_public_text(self.unit, "estimate unit")
        for assumption in self.assumptions:
            assert_public_text(assumption, "estimate assumption")
        return self


class PreflightReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    request_digest: StrictStr
    status: PreflightStatus
    diagnostics: tuple[Diagnostic, ...] = ()
    estimates: tuple[ResourceEstimate, ...] = ()
    capability_checks: tuple[CapabilityReport, ...] = ()
    authorization_checks: tuple[str, ...] = ()
    recheck_requirements: tuple[str, ...] = ()


def mode_a_capability_fixture(observed_at: str) -> tuple[CapabilityReport, ...]:
    """Static headless profile. This does not import optional packages."""
    packages = ("torch", "transformers", "streamlit", "plotly")
    return tuple(
        CapabilityReport(
            capability_id=package,
            status="unavailable",
            reason="optional package is outside the headless profile",
            prerequisites=(),
            evidence_scope="static_mode_a_profile",
            target_runtime="mode_a_headless",
            observed_at=observed_at,
        )
        for package in packages
    )


def mode_a_preflight_fixture(request_digest: str, observed_at: str) -> PreflightReport:
    return PreflightReport(
        request_digest=request_digest,
        status="ready",
        diagnostics=(),
        estimates=(
            ResourceEstimate(
                name="declared_parameter_count",
                value=6,
                unit="count",
                assumptions=("advisory count of resolved fields", "not an allocation"),
            ),
        ),
        capability_checks=mode_a_capability_fixture(observed_at),
        authorization_checks=("no_network", "no_model_weight_access"),
        recheck_requirements=("recheck_capabilities_immediately_before_any_future_run",),
    )
