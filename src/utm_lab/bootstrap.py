"""Composition root. Wires the packaged catalog and does not execute experiments."""

from dataclasses import dataclass

from utm_lab.catalog.loader import Catalog, load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.records import Provenance
from utm_lab.contracts.requests import ResolvedRequest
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
from utm_lab.estimates.autoregressive_sequence_factorization_handler import (
    AutoregressiveFactorizationHandler,
)
from utm_lab.estimates.bounded_proposal_repair_handler import (
    BoundedProposalRepairHandler,
)
from utm_lab.estimates.bounded_proposal_validation_handler import (
    BoundedProposalValidationHandler,
)
from utm_lab.estimates.bounded_retry_diagnostic_handler import BoundedRetryHandler
from utm_lab.estimates.bounded_workflow_simulation_handler import (
    BoundedWorkflowHandler,
)
from utm_lab.estimates.cache_latency_budget_handler import CacheLatencyHandler
from utm_lab.estimates.canary_promotion_simulation_handler import (
    CanaryPromotionHandler,
)
from utm_lab.estimates.capability_retention_gates_handler import (
    CapabilityRetentionHandler,
)
from utm_lab.estimates.cascade_cost_handler import CascadeCostHandler
from utm_lab.estimates.categorical_distribution_and_event_mass_handler import (
    CategoricalMassHandler,
)
from utm_lab.estimates.categorical_information_measures_handler import (
    CategoricalInformationHandler,
)
from utm_lab.estimates.causal_attention_handler import CausalAttentionHandler
from utm_lab.estimates.causal_nll_handler import CausalNllHandler
from utm_lab.estimates.checkpoint_scoring_handler import CheckpointScoringHandler
from utm_lab.estimates.circuit_breaker_simulation_handler import CircuitBreakerHandler
from utm_lab.estimates.constrained_policy_selection_handler import (
    ConstrainedPolicyHandler,
)
from utm_lab.estimates.constrained_route_selection_handler import (
    ConstrainedRouteHandler,
)
from utm_lab.estimates.context_authority_gate_handler import ContextAuthorityHandler
from utm_lab.estimates.continuous_batching_simulation_handler import (
    ContinuousBatchingHandler,
)
from utm_lab.estimates.cosine_top_k_ranking_handler import CosineTopKHandler
from utm_lab.estimates.dataset_snapshot_validation_handler import (
    DatasetSnapshotHandler,
)
from utm_lab.estimates.dependency_gated_tasks_handler import (
    DependencyGatedTaskHandler,
)
from utm_lab.estimates.discount_proposal_verification_handler import (
    DiscountProposalHandler,
)
from utm_lab.estimates.dpo_loss_handler import DpoLossHandler
from utm_lab.estimates.episode_latency_handler import EpisodeLatencyHandler
from utm_lab.estimates.expected_additive_risk_handler import ExpectedAdditiveRiskHandler
from utm_lab.estimates.feature_superposition_handler import FeatureSuperpositionHandler
from utm_lab.estimates.feedback_coverage_drift_handler import FeedbackCoverageHandler
from utm_lab.estimates.finite_indexed_aggregation_handler import (
    IndexedAggregationHandler,
)
from utm_lab.estimates.finite_mapping_properties_handler import (
    FiniteMappingHandler,
)
from utm_lab.estimates.finite_set_operations_handler import FiniteSetHandler
from utm_lab.estimates.fixed_compute_handler import FixedComputeHandler
from utm_lab.estimates.gated_e2e_composite_score_handler import GatedCompositeHandler
from utm_lab.estimates.gateway_route_admission_handler import GatewayRouteHandler
from utm_lab.estimates.gqa_swa_handler import GqaSwaHandler
from utm_lab.estimates.grouped_quantization_storage_handler import (
    GroupedQuantizationStorageHandler,
)
from utm_lab.estimates.handler import KvCacheHandler
from utm_lab.estimates.hardware_cost_tradeoff_handler import (
    HardwareTradeoffHandler,
)
from utm_lab.estimates.independent_stage_reliability_handler import (
    IndependentStageHandler,
)
from utm_lab.estimates.induction_pattern_handler import InductionPatternHandler
from utm_lab.estimates.joint_marginal_and_conditional_mass_handler import (
    JointMarginalHandler,
)
from utm_lab.estimates.kv_cache_attention_handler import KvCacheAttentionHandler
from utm_lab.estimates.latency_budget_critical_path_handler import LatencyBudgetHandler
from utm_lab.estimates.latency_penalized_episode_score_handler import (
    LatencyPenalizedHandler,
)
from utm_lab.estimates.layer_reconstruction_error_handler import (
    LayerReconstructionErrorHandler,
)
from utm_lab.estimates.learning_rate_schedule_handler import LearningRateScheduleHandler
from utm_lab.estimates.linear_map_basis_and_probes_handler import LinearMapHandler
from utm_lab.estimates.linear_map_image_and_kernel_handler import ImageKernelHandler
from utm_lab.estimates.lora_forward_merge_handler import LoraForwardMergeHandler
from utm_lab.estimates.masked_categorical_distribution_handler import (
    MaskedCategoricalHandler,
)
from utm_lab.estimates.memory_domain_capacity_handler import MemoryDomainHandler
from utm_lab.estimates.minhash_lsh_handler import MinHashLshHandler
from utm_lab.estimates.mock_agent_loop_handler import MockAgentHandler
from utm_lab.estimates.multi_head_attention_handler import MultiHeadAttentionHandler
from utm_lab.estimates.overlapping_token_windows_handler import OverlappingWindowHandler
from utm_lab.estimates.packed_causal_sequences_handler import (
    PackedCausalSequencesHandler,
)
from utm_lab.estimates.plan_adherence_handler import PlanAdherenceHandler
from utm_lab.estimates.planar_rotation_equivalence_handler import (
    PlanarRotationHandler,
)
from utm_lab.estimates.population_and_weighted_moments_handler import (
    PopulationMomentsHandler,
)
from utm_lab.estimates.position_wise_ffn_handler import PositionWiseFfnHandler
from utm_lab.estimates.prefix_context_packing_handler import PrefixContextPackingHandler
from utm_lab.estimates.projected_hidden_state_matching_handler import (
    ProjectedHiddenStateHandler,
)
from utm_lab.estimates.qkv_projection_shape_ledger_handler import QkvLedgerHandler
from utm_lab.estimates.reciprocal_rank_fusion_handler import ReciprocalRankFusionHandler
from utm_lab.estimates.rectangular_matrix_product_handler import (
    RectangularProductHandler,
)
from utm_lab.estimates.redacted_tool_step_trace_handler import RedactedToolStepHandler
from utm_lab.estimates.registry_lineage_handler import RegistryLineageHandler
from utm_lab.estimates.release_acceptance_gate_handler import ReleaseAcceptanceHandler
from utm_lab.estimates.release_manifest_fingerprint_handler import (
    ReleaseManifestHandler,
)
from utm_lab.estimates.repeated_run_consistency_handler import RepeatedRunHandler
from utm_lab.estimates.retraining_review_trigger_handler import (
    RetrainingReviewHandler,
)
from utm_lab.estimates.retrieval_ranking_metrics_handler import RetrievalRankingHandler
from utm_lab.estimates.rope_geometry_handler import RopeGeometryHandler
from utm_lab.estimates.scalar_affine_quantization_handler import (
    ScalarAffineQuantizationHandler,
)
from utm_lab.estimates.schema_violation_rate_handler import SchemaViolationHandler
from utm_lab.estimates.scoped_memory_read_handler import ScopedMemoryHandler
from utm_lab.estimates.slice_error_rate_comparison_handler import SliceErrorRateHandler
from utm_lab.estimates.source_mixture_handler import SourceMixtureHandler
from utm_lab.estimates.staged_etl_simulation_handler import StagedEtlHandler
from utm_lab.estimates.supplied_latency_summary_handler import (
    SuppliedLatencySummaryHandler,
)
from utm_lab.estimates.symmetric_granularity_handler import (
    SymmetricGranularityHandler,
)
from utm_lab.estimates.synthetic_arithmetic_handler import SyntheticArithmeticHandler
from utm_lab.estimates.synthetic_stream_metrics_handler import SyntheticStreamHandler
from utm_lab.estimates.team_latency_proxy_handler import TeamLatencyHandler
from utm_lab.estimates.temperature_scaled_distillation_handler import (
    TemperatureScaledDistillationHandler,
)
from utm_lab.estimates.temperature_softmax_and_greedy_handler import (
    TemperatureSoftmaxHandler,
)
from utm_lab.estimates.ticket_action_review_gate_handler import (
    TicketActionReviewHandler,
)
from utm_lab.estimates.timeout_recovery_handler import TimeoutRecoveryHandler
from utm_lab.estimates.token_normalization_handler import TokenNormalizationHandler
from utm_lab.estimates.topk_bucketed_kl_handler import TopkBucketedKlHandler
from utm_lab.estimates.transformer_cell_handler import PreNormCellHandler
from utm_lab.estimates.typed_tool_dispatch_handler import TypedToolDispatchHandler
from utm_lab.estimates.utf8_byte_tokenizer_handler import Utf8ByteTokenizerHandler
from utm_lab.estimates.utility_per_joule_handler import UtilityPerJouleHandler
from utm_lab.estimates.vector_distance_and_angle_handler import (
    VectorDistanceHandler,
)
from utm_lab.estimates.vector_projection_and_residual_handler import (
    VectorProjectionHandler,
)
from utm_lab.estimates.verified_tool_chain_handler import VerifiedToolChainHandler
from utm_lab.estimates.weight_handler import WeightMemoryHandler
from utm_lab.estimates.weighted_episode_success_handler import WeightedEpisodeHandler
from utm_lab.estimates.weighted_lora_composition_handler import (
    WeightedLoraCompositionHandler,
)
from utm_lab.estimates.windowed_token_throughput_handler import (
    WindowedThroughputHandler,
)
from utm_lab.estimates.worker_capacity_sizing_handler import WorkerCapacityHandler
from utm_lab.estimates.working_context_budget_planner_handler import (
    WorkingContextBudgetHandler,
)
from utm_lab.execution.clock import SystemClock
from utm_lab.execution.coordinator import Coordinator
from utm_lab.execution.memory import InMemoryStorage
from utm_lab.execution.ports import RuntimePort
from utm_lab.execution.provenance import ModeAProvenance
from utm_lab.execution.runtime import ModeARuntime

_FORMULA = (
    "kv_cache_bytes = 2 * batch * layers * cached_tokens * kv_heads * head_dim "
    "* bytes_per_element."
)
_WEIGHT_FORMULA = (
    "raw_weight_bytes = resident_parameter_count * bits_per_parameter / 8. "
    "adjusted_weight_bytes = raw_weight_bytes + weight_overhead_bytes. "
    "total_bytes = adjusted_weight_bytes + kv_cache_bytes + runtime_bytes. "
    "signed_headroom_bytes = usable_budget_bytes - total_bytes."
)
_FIXED_FORMULA = "C = k * N * D. Sweep D = C / (k * N). Intersection N = sqrt(C / (k * r)) and D = r * N."
_LATENCY_FORMULA = (
    "Category total = sum(repeat_count * duration_ms). "
    "Episode latency = inference + tool + retrieval + other."
)
_CASCADE_FORMULA = (
    "share = basis_points / 10000. "
    "expected_route_count = volume * share. "
    "expected_cost_per_request = sum(share * complete_path_cost). "
    "expected_total_cost = volume * expected_cost_per_request."
)
_GQA_FORMULA = (
    "payload_bytes = 2 * batch * layers * retained_tokens * scenario_kv_heads "
    "* head_dim * bytes_per_element. "
    "dense_pairs = n * (n + 1) // 2. "
    "sliding_pairs = n * m - m * (m - 1) // 2, where m = min(n, w)."
)
_ATTENTION_FORMULA = (
    "Q = X @ W_Q, K = X @ W_K, V = X @ W_V. "
    "S = (Q @ K.T) / sqrt(d_k). "
    "A is the causal row softmax of S. O = A @ V."
)
_MULTI_HEAD_FORMULA = (
    "Each head maps the same X to O_i. "
    "H = concat([O_1, ..., O_h], axis=1). O_attn = H @ W_O."
)
_ROPE_FORMULA = (
    "omega_r = 10000**(-2*r/d_h). "
    "absolute_position_score = dot(R(p)u, R(q)v). "
    "relative_position_score = dot(u, R(q-p)v)."
)
_NORMALIZATION_FORMULA = (
    "LayerNorm uses population variance and an affine shift. "
    "RMSNorm uses the root mean square and has no beta. "
    "Epsilon stays inside the square root."
)
_FFN_FORMULA = "Z = X @ W1 + b1. H = maximum(Z, 0). F = H @ W2 + b2."
_CELL_FORMULA = (
    "N1 = LN1(X). A_out = O_attn(N1). X_attn = X + A_out. "
    "N2 = LN2(X_attn). F = FFN(N2). X_out = X_attn + F."
)
_KV_PARITY_FORMULA = (
    "Both paths use the same bias-free projections. Scores divide by sqrt(d_k). "
    "The cached path prefills m rows and then attends one new row at a time."
)
_NLL_FORMULA = (
    "shifted = z - max(z). log_p = shifted - log(sum(exp(shifted))). "
    "p = exp(log_p). NLL = -log_p[target]. perplexity = exp(mean NLL)."
)
_FEATURE_FORMULA = (
    "G = D.T @ D. r = D @ s. readout = D.T @ r. "
    "signed_error = readout - s. mse = mean(signed_error**2)."
)
_CHECKPOINT_FORMULA = (
    "partial_credit = sum(counts) / (N * S). "
    "all_substeps_correct = count(counts == S) / N. "
    "change = later fraction - earlier fraction."
)
_INDUCTION_FORMULA = (
    "Query is tokens[n-1]. Match j copies it and records tokens[j+1]. "
    "Recency uses the greatest latest match position. "
    "Frequency uses the greatest support, then that position."
)
_UTF8_FORMULA = (
    "One strict UTF-8 byte is one token id in [0, 255]. "
    "ratio = token_count / max(1, code_point_count). "
    "weighted_ratio = sum(token_counts) / sum(code_point_counts)."
)
_MINHASH_FORMULA = (
    "J = intersection_count / union_count. "
    "signature_i = min((a_i * x + beta_i) mod p). "
    "One exactly equal band makes the pair an LSH candidate."
)
_LAYER_FORMULA = (
    "D = W - Wq. weight_MSE = sum(D**2) / (d_in*d_out). "
    "error = ||X @ D||_F**2 = trace(D.T @ (X.T @ X) @ D)."
)
_DISTILLATION_FORMULA = (
    "log_p_T = log_softmax(teacher / T). KL = sum(p_T * (log_p_T - log_q_T)). "
    "KD = T**2 * mean_KL. total = alpha*mean_CE + (1-alpha)*KD."
)
_BUCKET_FORMULA = (
    "full_KL = sum(exp(log_p) * (log_p - log_q)). "
    "bucketed_KL adds exp(logsumexp(omitted log_p)) * (log_p_other - log_q_other). "
    "KL_difference = full_KL - bucketed_KL."
)
_PROJECTED_FORMULA = (
    "S = H_S[active] @ W. Feature-axis LayerNorm uses population variance "
    "and (x - mean) / sqrt(variance + epsilon). "
    "MSE = total_SSE / (active_count * d_T)."
)
_LORA_FORMULA = (
    "scale = alpha/r. DeltaW = scale*(B @ A). Wmerged = W0 + DeltaW. "
    "Ybase = X @ W0.T. Yadapter = scale*((X @ A.T) @ B.T). "
    "Yunmerged = Ybase + Yadapter. Ymerged = X @ Wmerged.T."
)
_WEIGHTED_FORMULA = (
    "s_i = c_i*alpha_i/r_i. Delta_i = s_i*(B_i @ A_i). DeltaW = Delta_1 + Delta_2. "
    "B_concat joins the scaled B columns and A_stack stacks the A rows. "
    "Delta_concat = B_concat @ A_stack. "
    "Yunmerged = Ybase + Yadapter_1 + Yadapter_2. Ymerged = X @ (W0 + DeltaW).T. "
    "rank_bound = min(d_in, d_out, r_1+r_2)."
)
_SUPPLIED_FORMULA = (
    "mean = fsum(samples) / n. An even median averages the middle pair. "
    "rank = (95*n + 99) // 100. p95 = sorted_samples[rank-1]."
)
_STORAGE_FORMULA = (
    "weights = rows * cols. groups_per_row = ceil(cols / g). "
    "ceil_bytes(bits) = (bits + 7) // 8."
)
_SYMMETRIC_FORMULA = (
    "Q = 2**(b-1)-1. s = max(abs(w))/Q when the block is nonzero, else s = 1. "
    "q = clip(round_ties_to_even(w/s), -Q, Q). w_hat = s*q."
)
_AFFINE_FORMULA = (
    "raw = round_ties_to_even(x/s) + z; q = clip(raw, qmin, qmax); "
    "x_hat = s*(q-z)."
)
_DPO_FORMULA = (
    "delta = (sum(preferred policy) - sum(preferred reference)) "
    "- (sum(dispreferred policy) - sum(dispreferred reference)); "
    "z = beta * delta; loss = max(0, -z) + log1p(exp(-abs(z)))."
)
_PACKED_FORMULA = (
    "Flush a full block, flush a partial block before a sequence that would exceed L, "
    "pad every partial block to L, and flush the final partial block."
)
_SCHEDULE_FORMULA = (
    "Warmup: eta_max * (t/W) while W > 0 and t <= W. "
    "Otherwise eta_min + 0.5*(eta_max-eta_min)*(1 + cos(pi*(t-W)/(T-W)))."
)
_ARITHMETIC_FORMULA = (
    "expected = a*b + (a-b). "
    "incorrect_answer precedes duplicate, which precedes accepted. "
    "Only accepted rows reserve the ordered key (a, b)."
)
_MIXTURE_FORMULA = (
    "w_i = n_i**alpha for a positive mass. p_i = w_i / sum(w_j). "
    "quota_i = N * p_i. count_i starts at floor(quota_i). "
    "Largest remainders receive the leftover units."
)


@dataclass
class Application:
    """Headless application. Submit through the coordinator to run an experiment."""

    catalog: Catalog
    coordinator: Coordinator
    handler: KvCacheHandler
    weight_handler: WeightMemoryHandler
    fixed_handler: FixedComputeHandler
    latency_handler: EpisodeLatencyHandler
    cascade_handler: CascadeCostHandler
    gqa_handler: GqaSwaHandler
    attention_handler: CausalAttentionHandler
    multi_head_handler: MultiHeadAttentionHandler
    rope_handler: RopeGeometryHandler
    normalization_handler: TokenNormalizationHandler
    ffn_handler: PositionWiseFfnHandler
    cell_handler: PreNormCellHandler
    kv_parity_handler: KvCacheAttentionHandler
    nll_handler: CausalNllHandler
    feature_handler: FeatureSuperpositionHandler
    checkpoint_handler: CheckpointScoringHandler
    induction_handler: InductionPatternHandler
    utf8_handler: Utf8ByteTokenizerHandler
    minhash_handler: MinHashLshHandler
    mixture_handler: SourceMixtureHandler
    arithmetic_handler: SyntheticArithmeticHandler
    schedule_handler: LearningRateScheduleHandler
    packed_handler: PackedCausalSequencesHandler
    dpo_handler: DpoLossHandler
    affine_handler: ScalarAffineQuantizationHandler
    symmetric_handler: SymmetricGranularityHandler
    grouped_storage_handler: GroupedQuantizationStorageHandler
    layer_handler: LayerReconstructionErrorHandler
    supplied_latency_handler: SuppliedLatencySummaryHandler
    distillation_handler: TemperatureScaledDistillationHandler
    bucket_handler: TopkBucketedKlHandler
    projected_handler: ProjectedHiddenStateHandler
    lora_handler: LoraForwardMergeHandler
    weighted_handler: WeightedLoraCompositionHandler
    capability_handler: CapabilityRetentionHandler
    mock_handler: MockAgentHandler
    bounded_handler: BoundedRetryHandler
    planner_handler: WorkingContextBudgetHandler
    discount_handler: DiscountProposalHandler
    gated_handler: DependencyGatedTaskHandler
    masked_handler: MaskedCategoricalHandler
    repair_handler: BoundedProposalRepairHandler
    dispatch_handler: TypedToolDispatchHandler
    chain_handler: VerifiedToolChainHandler
    recovery_handler: TimeoutRecoveryHandler
    redacted_handler: RedactedToolStepHandler
    window_handler: OverlappingWindowHandler
    cosine_handler: CosineTopKHandler
    fusion_handler: ReciprocalRankFusionHandler
    prefix_handler: PrefixContextPackingHandler
    scoped_handler: ScopedMemoryHandler
    budget_handler: LatencyBudgetHandler
    cache_handler: CacheLatencyHandler
    breaker_handler: CircuitBreakerHandler
    gateway_handler: GatewayRouteHandler
    worker_handler: WorkerCapacityHandler
    manifest_handler: ReleaseManifestHandler
    lineage_handler: RegistryLineageHandler
    snapshot_handler: DatasetSnapshotHandler
    review_handler: RetrainingReviewHandler
    acceptance_handler: ReleaseAcceptanceHandler
    canary_handler: CanaryPromotionHandler
    feedback_handler: FeedbackCoverageHandler
    stream_handler: SyntheticStreamHandler
    throughput_handler: WindowedThroughputHandler
    memory_handler: MemoryDomainHandler
    batch_handler: ContinuousBatchingHandler
    ticket_handler: TicketActionReviewHandler
    risk_handler: ExpectedAdditiveRiskHandler
    violation_handler: SchemaViolationHandler
    slice_handler: SliceErrorRateHandler
    authority_handler: ContextAuthorityHandler
    stage_handler: IndependentStageHandler
    selection_handler: ConstrainedPolicyHandler
    workflow_handler: BoundedWorkflowHandler
    etl_handler: StagedEtlHandler
    composite_handler: GatedCompositeHandler
    adherence_handler: PlanAdherenceHandler
    retrieval_handler: RetrievalRankingHandler
    consistency_handler: RepeatedRunHandler
    success_handler: WeightedEpisodeHandler
    penalized_handler: LatencyPenalizedHandler
    joule_handler: UtilityPerJouleHandler
    routing_handler: ConstrainedRouteHandler
    validation_handler: BoundedProposalValidationHandler
    proxy_handler: TeamLatencyHandler
    hardware_handler: HardwareTradeoffHandler
    mapping_handler: FiniteMappingHandler
    sets_handler: FiniteSetHandler
    vector_handler: VectorDistanceHandler
    rotation_handler: PlanarRotationHandler
    aggregation_handler: IndexedAggregationHandler
    matrix_handler: RectangularProductHandler
    linear_handler: LinearMapHandler
    image_kernel_handler: ImageKernelHandler
    projection_handler: VectorProjectionHandler
    ledger_handler: QkvLedgerHandler
    categorical_handler: CategoricalMassHandler
    joint_handler: JointMarginalHandler
    moments_handler: PopulationMomentsHandler
    information_handler: CategoricalInformationHandler
    softmax_handler: TemperatureSoftmaxHandler
    factorization_handler: AutoregressiveFactorizationHandler
    runtime: RuntimePort
    storage: InMemoryStorage


class _CatalogProvenance:
    """Select the analytical provenance that belongs to the submitted experiment."""

    def __init__(self, ports: dict[str, ModeAProvenance]) -> None:
        self._ports = ports

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        return self._ports[experiment.experiment_id].build(experiment, request)


def compose(
    *,
    runtime: RuntimePort | None = None,
    max_export_bytes: int = 262_144,
) -> Application:
    catalog = load_catalog()
    experiments = {item.experiment_id: item for item in catalog.experiments}
    kv_cache = experiments.get(CHAPTER1_EXPERIMENT_ID)
    weight = experiments.get(WEIGHT_EXPERIMENT_ID)
    fixed = experiments.get(FIXED_COMPUTE_EXPERIMENT_ID)
    latency = experiments.get(LATENCY_EXPERIMENT_ID)
    cascade = experiments.get(CASCADE_EXPERIMENT_ID)
    gqa = experiments.get(GQA_EXPERIMENT_ID)
    attention = experiments.get(ATTENTION_EXPERIMENT_ID)
    multi_head = experiments.get(MULTI_HEAD_EXPERIMENT_ID)
    rope = experiments.get(ROPE_EXPERIMENT_ID)
    normalization = experiments.get(NORMALIZATION_EXPERIMENT_ID)
    ffn = experiments.get(FFN_EXPERIMENT_ID)
    cell = experiments.get(CELL_EXPERIMENT_ID)
    kv_parity = experiments.get(KV_PARITY_EXPERIMENT_ID)
    nll = experiments.get(NLL_EXPERIMENT_ID)
    feature = experiments.get(FEATURE_EXPERIMENT_ID)
    checkpoint = experiments.get(CHECKPOINT_EXPERIMENT_ID)
    induction = experiments.get(INDUCTION_EXPERIMENT_ID)
    utf8 = experiments.get(UTF8_EXPERIMENT_ID)
    minhash = experiments.get(MINHASH_EXPERIMENT_ID)
    mixture = experiments.get(SOURCE_MIXTURE_EXPERIMENT_ID)
    arithmetic = experiments.get(ARITHMETIC_EXPERIMENT_ID)
    schedule = experiments.get(SCHEDULE_EXPERIMENT_ID)
    packed = experiments.get(PACKED_EXPERIMENT_ID)
    dpo = experiments.get(DPO_EXPERIMENT_ID)
    affine = experiments.get(AFFINE_EXPERIMENT_ID)
    symmetric = experiments.get(SYMMETRIC_EXPERIMENT_ID)
    grouped = experiments.get(STORAGE_EXPERIMENT_ID)
    layer = experiments.get(LAYER_EXPERIMENT_ID)
    supplied = experiments.get(LATENCY_SUMMARY_EXPERIMENT_ID)
    distillation = experiments.get(DISTILLATION_EXPERIMENT_ID)
    bucket = experiments.get(BUCKET_EXPERIMENT_ID)
    projected = experiments.get(PROJECTED_EXPERIMENT_ID)
    lora = experiments.get(LORA_EXPERIMENT_ID)
    weighted = experiments.get(WEIGHTED_EXPERIMENT_ID)
    capability = experiments.get(CAPABILITY_EXPERIMENT_ID)
    mock = experiments.get(MOCK_EXPERIMENT_ID)
    bounded = experiments.get(BOUNDED_EXPERIMENT_ID)
    planner = experiments.get(PLANNER_EXPERIMENT_ID)
    discount = experiments.get(DISCOUNT_EXPERIMENT_ID)
    gated = experiments.get(GATED_EXPERIMENT_ID)
    masked = experiments.get(MASKED_EXPERIMENT_ID)
    repair = experiments.get(REPAIR_EXPERIMENT_ID)
    dispatch = experiments.get(DISPATCH_EXPERIMENT_ID)
    chain = experiments.get(CHAIN_EXPERIMENT_ID)
    recovery = experiments.get(RECOVERY_EXPERIMENT_ID)
    redacted = experiments.get(REDACTED_EXPERIMENT_ID)
    window = experiments.get(WINDOW_EXPERIMENT_ID)
    cosine = experiments.get(COSINE_EXPERIMENT_ID)
    fusion = experiments.get(FUSION_EXPERIMENT_ID)
    prefix = experiments.get(PREFIX_EXPERIMENT_ID)
    scoped = experiments.get(SCOPED_EXPERIMENT_ID)
    budget = experiments.get(LATENCY_BUDGET_EXPERIMENT_ID)
    cache = experiments.get(CACHE_EXPERIMENT_ID)
    breaker = experiments.get(CIRCUIT_BREAKER_EXPERIMENT_ID)
    gateway = experiments.get(GATEWAY_EXPERIMENT_ID)
    worker = experiments.get(WORKER_EXPERIMENT_ID)
    manifest = experiments.get(MANIFEST_EXPERIMENT_ID)
    lineage = experiments.get(LINEAGE_EXPERIMENT_ID)
    snapshot = experiments.get(SNAPSHOT_EXPERIMENT_ID)
    review = experiments.get(RETRAIN_EXPERIMENT_ID)
    acceptance = experiments.get(ACCEPTANCE_EXPERIMENT_ID)
    canary = experiments.get(CANARY_EXPERIMENT_ID)
    feedback = experiments.get(FEEDBACK_EXPERIMENT_ID)
    stream = experiments.get(STREAM_EXPERIMENT_ID)
    throughput = experiments.get(THROUGHPUT_EXPERIMENT_ID)
    memory = experiments.get(MEMORY_EXPERIMENT_ID)
    batch = experiments.get(BATCH_EXPERIMENT_ID)
    ticket = experiments.get(TICKET_EXPERIMENT_ID)
    risk = experiments.get(RISK_EXPERIMENT_ID)
    violation = experiments.get(VIOLATION_EXPERIMENT_ID)
    slice_rates = experiments.get(SLICE_EXPERIMENT_ID)
    authority = experiments.get(AUTHORITY_EXPERIMENT_ID)
    stage = experiments.get(STAGE_EXPERIMENT_ID)
    selection = experiments.get(SELECTION_EXPERIMENT_ID)
    workflow = experiments.get(WORKFLOW_EXPERIMENT_ID)
    etl = experiments.get(ETL_EXPERIMENT_ID)
    composite = experiments.get(COMPOSITE_EXPERIMENT_ID)
    adherence = experiments.get(ADHERENCE_EXPERIMENT_ID)
    retrieval = experiments.get(RETRIEVAL_EXPERIMENT_ID)
    consistency = experiments.get(CONSISTENCY_EXPERIMENT_ID)
    success = experiments.get(EPISODE_SUCCESS_EXPERIMENT_ID)
    penalized = experiments.get(PENALIZED_EXPERIMENT_ID)
    joule = experiments.get(UTILITY_EXPERIMENT_ID)
    routing = experiments.get(ROUTE_EXPERIMENT_ID)
    validation = experiments.get(VALIDATION_EXPERIMENT_ID)
    proxy = experiments.get(PROXY_EXPERIMENT_ID)
    hardware = experiments.get(HARDWARE_EXPERIMENT_ID)
    mapping = experiments.get(MAPPING_EXPERIMENT_ID)
    sets = experiments.get(SETS_EXPERIMENT_ID)
    vector = experiments.get(VECTOR_EXPERIMENT_ID)
    rotation = experiments.get(ROTATION_EXPERIMENT_ID)
    aggregation = experiments.get(AGGREGATION_EXPERIMENT_ID)
    matrix = experiments.get(PRODUCT_EXPERIMENT_ID)
    linear = experiments.get(LINEAR_EXPERIMENT_ID)
    image_kernel = experiments.get(IMAGE_EXPERIMENT_ID)
    projection = experiments.get(PROJECTION_EXPERIMENT_ID)
    ledger = experiments.get(LEDGER_EXPERIMENT_ID)
    categorical = experiments.get(CATEGORICAL_EXPERIMENT_ID)
    joint = experiments.get(JOINT_EXPERIMENT_ID)
    moments = experiments.get(MOMENTS_EXPERIMENT_ID)
    information = experiments.get(INFORMATION_EXPERIMENT_ID)
    softmax = experiments.get(SOFTMAX_EXPERIMENT_ID)
    factorization = experiments.get(FACTORIZATION_EXPERIMENT_ID)
    if (
        kv_cache is None
        or weight is None
        or fixed is None
        or latency is None
        or cascade is None
        or gqa is None
        or attention is None
        or multi_head is None
        or rope is None
        or normalization is None
        or ffn is None
        or cell is None
        or kv_parity is None
        or nll is None
        or feature is None
        or checkpoint is None
        or induction is None
        or utf8 is None
        or minhash is None
        or mixture is None
        or arithmetic is None
        or schedule is None
        or packed is None
        or dpo is None
        or affine is None
        or symmetric is None
        or grouped is None
        or layer is None
        or supplied is None
        or distillation is None
        or bucket is None
        or projected is None
        or lora is None
        or weighted is None
        or capability is None
        or mock is None
        or bounded is None
        or planner is None
        or discount is None
        or gated is None
        or masked is None
        or repair is None
        or dispatch is None
        or chain is None
        or recovery is None
        or redacted is None
        or window is None
        or cosine is None
        or fusion is None
        or prefix is None
        or scoped is None
        or budget is None
        or cache is None
        or breaker is None
        or gateway is None
        or worker is None
        or manifest is None
        or lineage is None
        or snapshot is None
        or review is None
        or acceptance is None
        or canary is None
        or feedback is None
        or stream is None
        or throughput is None
        or memory is None
        or batch is None
        or ticket is None
        or risk is None
        or violation is None
        or slice_rates is None
        or authority is None
        or stage is None
        or selection is None
        or workflow is None
        or etl is None
        or composite is None
        or adherence is None
        or retrieval is None
        or consistency is None
        or success is None
        or penalized is None
        or joule is None
        or routing is None
        or validation is None
        or proxy is None
        or hardware is None
        or mapping is None
        or sets is None
        or vector is None
        or rotation is None
        or aggregation is None
        or matrix is None
        or linear is None
        or image_kernel is None
        or projection is None
        or ledger is None
        or categorical is None
        or joint is None
        or moments is None
        or information is None
        or softmax is None
        or factorization is None
    ):
        raise LookupError("composition root expected the packaged estimators")
    handler = KvCacheHandler()
    weight_handler = WeightMemoryHandler()
    fixed_handler = FixedComputeHandler()
    latency_handler = EpisodeLatencyHandler()
    cascade_handler = CascadeCostHandler()
    gqa_handler = GqaSwaHandler()
    attention_handler = CausalAttentionHandler()
    multi_head_handler = MultiHeadAttentionHandler()
    rope_handler = RopeGeometryHandler()
    normalization_handler = TokenNormalizationHandler()
    ffn_handler = PositionWiseFfnHandler()
    cell_handler = PreNormCellHandler()
    kv_parity_handler = KvCacheAttentionHandler()
    nll_handler = CausalNllHandler()
    feature_handler = FeatureSuperpositionHandler()
    checkpoint_handler = CheckpointScoringHandler()
    induction_handler = InductionPatternHandler()
    utf8_handler = Utf8ByteTokenizerHandler()
    minhash_handler = MinHashLshHandler()
    mixture_handler = SourceMixtureHandler()
    arithmetic_handler = SyntheticArithmeticHandler()
    schedule_handler = LearningRateScheduleHandler()
    packed_handler = PackedCausalSequencesHandler()
    dpo_handler = DpoLossHandler()
    affine_handler = ScalarAffineQuantizationHandler()
    symmetric_handler = SymmetricGranularityHandler()
    grouped_storage_handler = GroupedQuantizationStorageHandler()
    layer_handler = LayerReconstructionErrorHandler()
    supplied_latency_handler = SuppliedLatencySummaryHandler()
    distillation_handler = TemperatureScaledDistillationHandler()
    bucket_handler = TopkBucketedKlHandler()
    projected_handler = ProjectedHiddenStateHandler()
    lora_handler = LoraForwardMergeHandler()
    weighted_handler = WeightedLoraCompositionHandler()
    capability_handler = CapabilityRetentionHandler()
    mock_handler = MockAgentHandler()
    bounded_handler = BoundedRetryHandler()
    planner_handler = WorkingContextBudgetHandler()
    discount_handler = DiscountProposalHandler()
    gated_handler = DependencyGatedTaskHandler()
    masked_handler = MaskedCategoricalHandler()
    repair_handler = BoundedProposalRepairHandler()
    dispatch_handler = TypedToolDispatchHandler()
    chain_handler = VerifiedToolChainHandler()
    recovery_handler = TimeoutRecoveryHandler()
    redacted_handler = RedactedToolStepHandler()
    window_handler = OverlappingWindowHandler()
    cosine_handler = CosineTopKHandler()
    fusion_handler = ReciprocalRankFusionHandler()
    prefix_handler = PrefixContextPackingHandler()
    scoped_handler = ScopedMemoryHandler()
    budget_handler = LatencyBudgetHandler()
    cache_handler = CacheLatencyHandler()
    breaker_handler = CircuitBreakerHandler()
    gateway_handler = GatewayRouteHandler()
    worker_handler = WorkerCapacityHandler()
    manifest_handler = ReleaseManifestHandler()
    lineage_handler = RegistryLineageHandler()
    snapshot_handler = DatasetSnapshotHandler()
    review_handler = RetrainingReviewHandler()
    acceptance_handler = ReleaseAcceptanceHandler()
    canary_handler = CanaryPromotionHandler()
    feedback_handler = FeedbackCoverageHandler()
    stream_handler = SyntheticStreamHandler()
    throughput_handler = WindowedThroughputHandler()
    memory_handler = MemoryDomainHandler()
    batch_handler = ContinuousBatchingHandler()
    ticket_handler = TicketActionReviewHandler()
    risk_handler = ExpectedAdditiveRiskHandler()
    violation_handler = SchemaViolationHandler()
    slice_handler = SliceErrorRateHandler()
    authority_handler = ContextAuthorityHandler()
    stage_handler = IndependentStageHandler()
    selection_handler = ConstrainedPolicyHandler()
    workflow_handler = BoundedWorkflowHandler()
    etl_handler = StagedEtlHandler()
    composite_handler = GatedCompositeHandler()
    adherence_handler = PlanAdherenceHandler()
    retrieval_handler = RetrievalRankingHandler()
    consistency_handler = RepeatedRunHandler()
    success_handler = WeightedEpisodeHandler()
    penalized_handler = LatencyPenalizedHandler()
    joule_handler = UtilityPerJouleHandler()
    routing_handler = ConstrainedRouteHandler()
    validation_handler = BoundedProposalValidationHandler()
    proxy_handler = TeamLatencyHandler()
    hardware_handler = HardwareTradeoffHandler()
    mapping_handler = FiniteMappingHandler()
    sets_handler = FiniteSetHandler()
    vector_handler = VectorDistanceHandler()
    rotation_handler = PlanarRotationHandler()
    aggregation_handler = IndexedAggregationHandler()
    matrix_handler = RectangularProductHandler()
    linear_handler = LinearMapHandler()
    image_kernel_handler = ImageKernelHandler()
    projection_handler = VectorProjectionHandler()
    ledger_handler = QkvLedgerHandler()
    categorical_handler = CategoricalMassHandler()
    joint_handler = JointMarginalHandler()
    moments_handler = PopulationMomentsHandler()
    information_handler = CategoricalInformationHandler()
    softmax_handler = TemperatureSoftmaxHandler()
    factorization_handler = AutoregressiveFactorizationHandler()
    chosen_runtime = ModeARuntime() if runtime is None else runtime
    storage = InMemoryStorage()
    coordinator = Coordinator(
        catalog=catalog,
        registry={
            kv_cache.experiment_id: (kv_cache, handler),
            weight.experiment_id: (weight, weight_handler),
            fixed.experiment_id: (fixed, fixed_handler),
            latency.experiment_id: (latency, latency_handler),
            cascade.experiment_id: (cascade, cascade_handler),
            gqa.experiment_id: (gqa, gqa_handler),
            attention.experiment_id: (attention, attention_handler),
            multi_head.experiment_id: (multi_head, multi_head_handler),
            rope.experiment_id: (rope, rope_handler),
            normalization.experiment_id: (normalization, normalization_handler),
            ffn.experiment_id: (ffn, ffn_handler),
            cell.experiment_id: (cell, cell_handler),
            kv_parity.experiment_id: (kv_parity, kv_parity_handler),
            nll.experiment_id: (nll, nll_handler),
            feature.experiment_id: (feature, feature_handler),
            checkpoint.experiment_id: (checkpoint, checkpoint_handler),
            induction.experiment_id: (induction, induction_handler),
            utf8.experiment_id: (utf8, utf8_handler),
            minhash.experiment_id: (minhash, minhash_handler),
            mixture.experiment_id: (mixture, mixture_handler),
            arithmetic.experiment_id: (arithmetic, arithmetic_handler),
            schedule.experiment_id: (schedule, schedule_handler),
            packed.experiment_id: (packed, packed_handler),
            dpo.experiment_id: (dpo, dpo_handler),
            affine.experiment_id: (affine, affine_handler),
            symmetric.experiment_id: (symmetric, symmetric_handler),
            grouped.experiment_id: (grouped, grouped_storage_handler),
            layer.experiment_id: (layer, layer_handler),
            supplied.experiment_id: (supplied, supplied_latency_handler),
            distillation.experiment_id: (distillation, distillation_handler),
            bucket.experiment_id: (bucket, bucket_handler),
            projected.experiment_id: (projected, projected_handler),
            lora.experiment_id: (lora, lora_handler),
            weighted.experiment_id: (weighted, weighted_handler),
            capability.experiment_id: (capability, capability_handler),
            mock.experiment_id: (mock, mock_handler),
            bounded.experiment_id: (bounded, bounded_handler),
            planner.experiment_id: (planner, planner_handler),
            discount.experiment_id: (discount, discount_handler),
            gated.experiment_id: (gated, gated_handler),
            masked.experiment_id: (masked, masked_handler),
            repair.experiment_id: (repair, repair_handler),
            dispatch.experiment_id: (dispatch, dispatch_handler),
            chain.experiment_id: (chain, chain_handler),
            recovery.experiment_id: (recovery, recovery_handler),
            redacted.experiment_id: (redacted, redacted_handler),
            window.experiment_id: (window, window_handler),
            cosine.experiment_id: (cosine, cosine_handler),
            fusion.experiment_id: (fusion, fusion_handler),
            prefix.experiment_id: (prefix, prefix_handler),
            scoped.experiment_id: (scoped, scoped_handler),
            budget.experiment_id: (budget, budget_handler),
            cache.experiment_id: (cache, cache_handler),
            breaker.experiment_id: (breaker, breaker_handler),
            gateway.experiment_id: (gateway, gateway_handler),
            worker.experiment_id: (worker, worker_handler),
            manifest.experiment_id: (manifest, manifest_handler),
            lineage.experiment_id: (lineage, lineage_handler),
            snapshot.experiment_id: (snapshot, snapshot_handler),
            review.experiment_id: (review, review_handler),
            acceptance.experiment_id: (acceptance, acceptance_handler),
            canary.experiment_id: (canary, canary_handler),
            feedback.experiment_id: (feedback, feedback_handler),
            stream.experiment_id: (stream, stream_handler),
            throughput.experiment_id: (throughput, throughput_handler),
            memory.experiment_id: (memory, memory_handler),
            batch.experiment_id: (batch, batch_handler),
            ticket.experiment_id: (ticket, ticket_handler),
            risk.experiment_id: (risk, risk_handler),
            violation.experiment_id: (violation, violation_handler),
            slice_rates.experiment_id: (slice_rates, slice_handler),
            authority.experiment_id: (authority, authority_handler),
            stage.experiment_id: (stage, stage_handler),
            selection.experiment_id: (selection, selection_handler),
            workflow.experiment_id: (workflow, workflow_handler),
            etl.experiment_id: (etl, etl_handler),
            composite.experiment_id: (composite, composite_handler),
            adherence.experiment_id: (adherence, adherence_handler),
            retrieval.experiment_id: (retrieval, retrieval_handler),
            consistency.experiment_id: (consistency, consistency_handler),
            success.experiment_id: (success, success_handler),
            penalized.experiment_id: (penalized, penalized_handler),
            joule.experiment_id: (joule, joule_handler),
            routing.experiment_id: (routing, routing_handler),
            validation.experiment_id: (validation, validation_handler),
            proxy.experiment_id: (proxy, proxy_handler),
            hardware.experiment_id: (hardware, hardware_handler),
            mapping.experiment_id: (mapping, mapping_handler),
            sets.experiment_id: (sets, sets_handler),
            vector.experiment_id: (vector, vector_handler),
            rotation.experiment_id: (rotation, rotation_handler),
            aggregation.experiment_id: (aggregation, aggregation_handler),
            matrix.experiment_id: (matrix, matrix_handler),
            linear.experiment_id: (linear, linear_handler),
            image_kernel.experiment_id: (image_kernel, image_kernel_handler),
            projection.experiment_id: (projection, projection_handler),
            ledger.experiment_id: (ledger, ledger_handler),
            categorical.experiment_id: (categorical, categorical_handler),
            joint.experiment_id: (joint, joint_handler),
            moments.experiment_id: (moments, moments_handler),
            information.experiment_id: (information, information_handler),
            softmax.experiment_id: (softmax, softmax_handler),
            factorization.experiment_id: (factorization, factorization_handler),
        },
        runtime=chosen_runtime,
        clock=SystemClock(),
        storage=storage,
        provenance=_CatalogProvenance(
            {
                kv_cache.experiment_id: _kv_provenance(kv_cache.assumptions),
                weight.experiment_id: _weight_provenance(weight.assumptions),
                fixed.experiment_id: _fixed_provenance(fixed.assumptions),
                latency.experiment_id: _latency_provenance(latency.assumptions),
                cascade.experiment_id: _cascade_provenance(cascade.assumptions),
                gqa.experiment_id: _gqa_provenance(gqa.assumptions),
                attention.experiment_id: _attention_provenance(attention.assumptions),
                multi_head.experiment_id: _multi_head_provenance(multi_head.assumptions),
                rope.experiment_id: _rope_provenance(rope.assumptions),
                normalization.experiment_id: _normalization_provenance(normalization.assumptions),
                ffn.experiment_id: _ffn_provenance(ffn.assumptions),
                cell.experiment_id: _cell_provenance(cell.assumptions),
                kv_parity.experiment_id: _kv_parity_provenance(kv_parity.assumptions),
                nll.experiment_id: _nll_provenance(nll.assumptions),
                feature.experiment_id: _feature_provenance(feature.assumptions),
                checkpoint.experiment_id: _checkpoint_provenance(checkpoint.assumptions),
                induction.experiment_id: _induction_provenance(induction.assumptions),
                utf8.experiment_id: _utf8_provenance(utf8.assumptions),
                minhash.experiment_id: _minhash_provenance(minhash.assumptions),
                mixture.experiment_id: _mixture_provenance(mixture.assumptions),
                arithmetic.experiment_id: _arithmetic_provenance(arithmetic.assumptions),
                schedule.experiment_id: _schedule_provenance(schedule.assumptions),
                packed.experiment_id: _packed_provenance(packed.assumptions),
                dpo.experiment_id: _dpo_provenance(dpo.assumptions),
                affine.experiment_id: _affine_provenance(affine.assumptions),
                symmetric.experiment_id: _symmetric_provenance(symmetric.assumptions),
                grouped.experiment_id: _grouped_storage_provenance(grouped.assumptions),
                layer.experiment_id: _layer_provenance(layer.assumptions),
                supplied.experiment_id: _supplied_latency_provenance(supplied.assumptions),
                distillation.experiment_id: _distillation_provenance(distillation.assumptions),
                bucket.experiment_id: _bucket_provenance(bucket.assumptions),
                projected.experiment_id: _projected_provenance(projected.assumptions),
                lora.experiment_id: _lora_provenance(lora.assumptions),
                weighted.experiment_id: _weighted_provenance(weighted.assumptions),
                capability.experiment_id: _capability_provenance(capability.assumptions),
                mock.experiment_id: _mock_provenance(mock.assumptions),
                bounded.experiment_id: _bounded_provenance(bounded.assumptions),
                planner.experiment_id: _planner_provenance(planner.assumptions),
                discount.experiment_id: _discount_provenance(discount.assumptions),
                gated.experiment_id: _gated_provenance(gated.assumptions),
                masked.experiment_id: _masked_provenance(masked.assumptions),
                repair.experiment_id: _repair_provenance(repair.assumptions),
                dispatch.experiment_id: _dispatch_provenance(dispatch.assumptions),
                chain.experiment_id: _chain_provenance(chain.assumptions),
                recovery.experiment_id: _recovery_provenance(recovery.assumptions),
                redacted.experiment_id: _redacted_provenance(redacted.assumptions),
                window.experiment_id: _window_provenance(window.assumptions),
                cosine.experiment_id: _cosine_provenance(cosine.assumptions),
                fusion.experiment_id: _fusion_provenance(fusion.assumptions),
                prefix.experiment_id: _prefix_provenance(prefix.assumptions),
                scoped.experiment_id: _scoped_provenance(scoped.assumptions),
                budget.experiment_id: _latency_budget_provenance(budget.assumptions),
                cache.experiment_id: _cache_provenance(cache.assumptions),
                breaker.experiment_id: _breaker_provenance(breaker.assumptions),
                gateway.experiment_id: _gateway_provenance(gateway.assumptions),
                worker.experiment_id: _worker_provenance(worker.assumptions),
                manifest.experiment_id: _manifest_provenance(manifest.assumptions),
                lineage.experiment_id: _lineage_provenance(lineage.assumptions),
                snapshot.experiment_id: _snapshot_provenance(snapshot.assumptions),
                review.experiment_id: _review_provenance(review.assumptions),
                acceptance.experiment_id: _acceptance_provenance(acceptance.assumptions),
                canary.experiment_id: _canary_provenance(canary.assumptions),
                feedback.experiment_id: _feedback_provenance(feedback.assumptions),
                stream.experiment_id: _stream_provenance(stream.assumptions),
                throughput.experiment_id: _throughput_provenance(throughput.assumptions),
                memory.experiment_id: _memory_provenance(memory.assumptions),
                batch.experiment_id: _batch_provenance(batch.assumptions),
                ticket.experiment_id: _ticket_provenance(ticket.assumptions),
                risk.experiment_id: _risk_provenance(risk.assumptions),
                violation.experiment_id: _violation_provenance(violation.assumptions),
                slice_rates.experiment_id: _slice_provenance(slice_rates.assumptions),
                authority.experiment_id: _authority_provenance(authority.assumptions),
                stage.experiment_id: _stage_provenance(stage.assumptions),
                selection.experiment_id: _selection_provenance(selection.assumptions),
                workflow.experiment_id: _workflow_provenance(workflow.assumptions),
                etl.experiment_id: _etl_provenance(etl.assumptions),
                composite.experiment_id: _composite_provenance(composite.assumptions),
                adherence.experiment_id: _adherence_provenance(adherence.assumptions),
                retrieval.experiment_id: _retrieval_provenance(retrieval.assumptions),
                consistency.experiment_id: _consistency_provenance(consistency.assumptions),
                success.experiment_id: _episode_success_provenance(success.assumptions),
                penalized.experiment_id: _penalized_provenance(penalized.assumptions),
                joule.experiment_id: _utility_provenance(joule.assumptions),
                routing.experiment_id: _routing_provenance(routing.assumptions),
                validation.experiment_id: _validation_provenance(validation.assumptions),
                proxy.experiment_id: _proxy_provenance(proxy.assumptions),
                hardware.experiment_id: _hardware_provenance(hardware.assumptions),
                mapping.experiment_id: _mapping_provenance(mapping.assumptions),
                sets.experiment_id: _sets_provenance(sets.assumptions),
                vector.experiment_id: _vector_provenance(vector.assumptions),
                rotation.experiment_id: _rotation_provenance(rotation.assumptions),
                aggregation.experiment_id: _aggregation_provenance(aggregation.assumptions),
                matrix.experiment_id: _matrix_provenance(matrix.assumptions),
                linear.experiment_id: _linear_provenance(linear.assumptions),
                image_kernel.experiment_id: _image_kernel_provenance(image_kernel.assumptions),
                projection.experiment_id: _projection_provenance(projection.assumptions),
                ledger.experiment_id: _ledger_provenance(ledger.assumptions),
                categorical.experiment_id: _categorical_provenance(categorical.assumptions),
                joint.experiment_id: _joint_provenance(joint.assumptions),
                moments.experiment_id: _moments_provenance(moments.assumptions),
                information.experiment_id: _information_provenance(information.assumptions),
                softmax.experiment_id: _softmax_provenance(softmax.assumptions),
                factorization.experiment_id: _factorization_provenance(factorization.assumptions),
            }
        ),
        max_export_bytes=max_export_bytes,
    )
    return Application(
        catalog=catalog,
        coordinator=coordinator,
        handler=handler,
        weight_handler=weight_handler,
        fixed_handler=fixed_handler,
        latency_handler=latency_handler,
        cascade_handler=cascade_handler,
        gqa_handler=gqa_handler,
        attention_handler=attention_handler,
        multi_head_handler=multi_head_handler,
        rope_handler=rope_handler,
        normalization_handler=normalization_handler,
        ffn_handler=ffn_handler,
        cell_handler=cell_handler,
        kv_parity_handler=kv_parity_handler,
        nll_handler=nll_handler,
        feature_handler=feature_handler,
        checkpoint_handler=checkpoint_handler,
        induction_handler=induction_handler,
        utf8_handler=utf8_handler,
        minhash_handler=minhash_handler,
        mixture_handler=mixture_handler,
        arithmetic_handler=arithmetic_handler,
        schedule_handler=schedule_handler,
        packed_handler=packed_handler,
        dpo_handler=dpo_handler,
        affine_handler=affine_handler,
        symmetric_handler=symmetric_handler,
        grouped_storage_handler=grouped_storage_handler,
        layer_handler=layer_handler,
        supplied_latency_handler=supplied_latency_handler,
        distillation_handler=distillation_handler,
        bucket_handler=bucket_handler,
        projected_handler=projected_handler,
        lora_handler=lora_handler,
        weighted_handler=weighted_handler,
        capability_handler=capability_handler,
        mock_handler=mock_handler,
        bounded_handler=bounded_handler,
        planner_handler=planner_handler,
        discount_handler=discount_handler,
        gated_handler=gated_handler,
        masked_handler=masked_handler,
        repair_handler=repair_handler,
        dispatch_handler=dispatch_handler,
        chain_handler=chain_handler,
        recovery_handler=recovery_handler,
        redacted_handler=redacted_handler,
        window_handler=window_handler,
        cosine_handler=cosine_handler,
        fusion_handler=fusion_handler,
        prefix_handler=prefix_handler,
        scoped_handler=scoped_handler,
        budget_handler=budget_handler,
        cache_handler=cache_handler,
        breaker_handler=breaker_handler,
        gateway_handler=gateway_handler,
        worker_handler=worker_handler,
        manifest_handler=manifest_handler,
        lineage_handler=lineage_handler,
        snapshot_handler=snapshot_handler,
        review_handler=review_handler,
        acceptance_handler=acceptance_handler,
        canary_handler=canary_handler,
        feedback_handler=feedback_handler,
        stream_handler=stream_handler,
        throughput_handler=throughput_handler,
        memory_handler=memory_handler,
        batch_handler=batch_handler,
        ticket_handler=ticket_handler,
        risk_handler=risk_handler,
        violation_handler=violation_handler,
        slice_handler=slice_handler,
        authority_handler=authority_handler,
        stage_handler=stage_handler,
        selection_handler=selection_handler,
        workflow_handler=workflow_handler,
        etl_handler=etl_handler,
        composite_handler=composite_handler,
        adherence_handler=adherence_handler,
        retrieval_handler=retrieval_handler,
        consistency_handler=consistency_handler,
        success_handler=success_handler,
        penalized_handler=penalized_handler,
        joule_handler=joule_handler,
        routing_handler=routing_handler,
        validation_handler=validation_handler,
        proxy_handler=proxy_handler,
        hardware_handler=hardware_handler,
        mapping_handler=mapping_handler,
        sets_handler=sets_handler,
        vector_handler=vector_handler,
        rotation_handler=rotation_handler,
        aggregation_handler=aggregation_handler,
        matrix_handler=matrix_handler,
        linear_handler=linear_handler,
        image_kernel_handler=image_kernel_handler,
        projection_handler=projection_handler,
        ledger_handler=ledger_handler,
        categorical_handler=categorical_handler,
        joint_handler=joint_handler,
        moments_handler=moments_handler,
        information_handler=information_handler,
        softmax_handler=softmax_handler,
        factorization_handler=factorization_handler,
        runtime=chosen_runtime,
        storage=storage,
    )


def _kv_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return ModeAProvenance(
        evidence_scope="analytical_kv_cache_payload",
        limitations=(
            "analytical KV-cache payload estimate",
            _FORMULA,
            "The factor 2 counts keys and values.",
            *assumptions,
        ),
    )


def _weight_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return ModeAProvenance(
        evidence_scope="analytical_weight_memory_budget",
        limitations=(
            "analytical resident-weight and memory-budget estimate",
            _WEIGHT_FORMULA,
            *assumptions,
        ),
    )


def _fixed_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return ModeAProvenance(
        evidence_scope="analytical_fixed_compute_allocation",
        limitations=(
            "analytical fixed-compute allocation estimate",
            _FIXED_FORMULA,
            *assumptions,
        ),
    )


def _latency_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return ModeAProvenance(
        evidence_scope="analytical_sequential_episode_latency",
        limitations=(
            "analytical sequential episode latency estimate",
            _LATENCY_FORMULA,
            *assumptions,
        ),
    )


def _cascade_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return ModeAProvenance(
        evidence_scope="analytical_expected_cascade_cost",
        limitations=(
            "analytical expected cascade cost",
            _CASCADE_FORMULA,
            *assumptions,
        ),
    )


class _NormalizationProvenance(ModeAProvenance):
    """Record the selected variant and epsilon beside the shared convention."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        variant = request.parameters["variant"]
        epsilon = request.parameters["epsilon"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Selected variant is {variant}.",
                    f"Epsilon {format(float(epsilon), '.16g')} stays inside the square root.",
                )
            }
        )


class _CellProvenance(ModeAProvenance):
    """Record whether this run rotated Q and K."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        enabled = request.parameters["rope"]
        setting = "RoPE is enabled." if enabled else "RoPE is disabled."
        return provenance.model_copy(update={"limitations": (*provenance.limitations, setting)})


class _KvParityProvenance(ModeAProvenance):
    """Record the prefix length and whether keys were rotated."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        prefix = request.parameters["prefix_length"]
        enabled = request.parameters["rope"]
        setting = "RoPE is enabled." if enabled else "RoPE is disabled."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Prefix length is {prefix}.",
                    "Absolute positions run from 0 through n-1.",
                    setting,
                )
            }
        )


class _NllProvenance(ModeAProvenance):
    """Record indexing, the mask, and the active-target count for this run."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        tokens = request.parameters["tokens"]
        mask = request.parameters.get("mask")
        rows = len(tokens) - 1
        active = rows if mask is None else sum(1 for bit in mask if bit)
        mask_text = "Mask is supplied." if mask is not None else "Mask is omitted."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Logit row i predicts tokens[i+1].",
                    mask_text,
                    "A true mask entry is active. Losses and entropy are in nats.",
                    "Stable log-softmax, masked reductions, and perplexity are derived.",
                    "Arithmetic is IEEE-754 binary64. Resolved inputs are frozen by the request digest.",
                    f"Active target count is {active}.",
                )
            }
        )


class _FeatureProvenance(ModeAProvenance):
    """Record the tied readout and the frozen case count."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        cases = request.parameters["case_count"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Tied readout is D.T @ (D @ s).",
                    "The dictionary and fixtures are supplementary synthetic mathematics.",
                    "Comparisons use relative tolerance 1e-12 and absolute tolerance 1e-12.",
                    "rank(G) <= d. No inverse or numerical rank is computed.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Case count is {cases}.",
                )
            }
        )


class _CheckpointProvenance(ModeAProvenance):
    """Record both scoring rules and the frozen checkpoint count."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        checkpoints = request.parameters["checkpoint_count"]
        items = request.parameters["item_count"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Item columns stay aligned across checkpoints.",
                    "Partial credit divides the count sum by N * S.",
                    "All-substeps-correct is a synthetic exact-match proxy.",
                    "Both rules score the same supplied outcomes.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Checkpoint count is {checkpoints}. Item count is {items}.",
                )
            }
        )


class _InductionProvenance(ModeAProvenance):
    """Record both selection rules and the frozen sequence length."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        length = request.parameters["length"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Recency selects the greatest latest match position.",
                    "Frequency selects the greatest support, then the greatest latest match position.",
                    "No match leaves the selected ids absent, reason no_match, with no numeric value.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Sequence length is {length}.",
                )
            }
        )


class _Utf8Provenance(ModeAProvenance):
    """Record the byte convention, denominator, and warning rule."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        terms = request.parameters["term_count"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Encoding is strict UTF-8. One byte is one token id in [0, 255].",
                    "The ratio denominator is max(1, Unicode code point count).",
                    "Code points are not grapheme clusters.",
                    "warning = unweighted_mean > 0.50.",
                    "A zero code-point total leaves the weighted ratio unavailable.",
                    "The weighted ratio and strict round trip are supplementary.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Term count is {terms}.",
                )
            }
        )


class _MinhashProvenance(ModeAProvenance):
    """Record the hash family, band split, and inclusive threshold for this run."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        width = request.parameters["shingle_width"]
        signature = request.parameters["signature_length"]
        bands = request.parameters["band_count"]
        threshold = request.parameters["threshold"]
        documents = request.parameters["document_count"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Empty and whitespace-only documents are excluded from pairs.",
                    "BLAKE2b digest_size=8, big-endian. p = 2**61 - 1. Random(42) draws a then beta.",
                    f"Shingle width is {width}, signature length is {signature}, and band count is {bands}.",
                    f"Inclusive threshold is {format(float(threshold), '.16g')}.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Document count is {documents}.",
                )
            }
        )


class _MixtureProvenance(ModeAProvenance):
    """Record the weight rule, exact arithmetic, and tie break for this run."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        alpha = request.parameters["alpha"]
        budget = request.parameters["budget"]
        sources = request.parameters["source_count"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Alpha 0 uses exact unit weights. Alpha 1 uses exact integer masses.",
                    "Interior alpha uses binary64 powering and Fraction of that value.",
                    "Largest-remainder ties break toward the earliest input index.",
                    "Ideal quotas and integer apportionment are supplementary.",
                    f"Alpha is {format(float(alpha), '.16g')} and the planning budget is {budget}.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Source count is {sources}.",
                )
            }
        )


class _ArithmeticProvenance(ModeAProvenance):
    """Record the formula, status order, and fresh deduplication set."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        rows = request.parameters["row_count"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "expected = a*b + (a-b), using exact integer arithmetic.",
                    "incorrect_answer precedes duplicate, which precedes accepted.",
                    "Only accepted rows reserve the ordered key (a, b).",
                    "Each run starts with an empty ordered-seed deduplication set.",
                    "The row ledger and ordered-seed deduplication are supplementary.",
                    "Figure 4.4 is pipeline context.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Row count is {rows}.",
                )
            }
        )


class _ScheduleProvenance(ModeAProvenance):
    """Record the endpoint policy, coordinate convention, and binary64 precision."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        total = request.parameters["total_steps"]
        warmup = request.parameters["warmup_steps"]
        if warmup == 0:
            policy = "no_warmup"
        elif warmup == total:
            policy = "warmup_only"
        else:
            policy = "warmup_cosine"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Schedule policy is {policy}.",
                    "t is a zero-based coordinate on [0, T], including both endpoints.",
                    "W=0 starts at eta_max. W=T finishes at eta_max. 0<W<T finishes at eta_min.",
                    "Configured endpoints are exact. A zero denominator is not evaluated.",
                    "Arithmetic is IEEE-754 binary64.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Total steps are {total} and warmup steps are {warmup}.",
                )
            }
        )


class _PackedProvenance(ModeAProvenance):
    """Record greedy packing, mask polarity, and the label convention."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        blocks = request.parameters["block_count"]
        length = request.parameters["block_length"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Sequences are packed greedily in supplied order and are never split.",
                    "Mask polarity is 1 for permitted and 0 for forbidden.",
                    "Padding is identified by segment -1, not by the pad ID.",
                    "Labels are already shifted. A missing same-segment target is -100.",
                    "Empty inner sequences and sequences longer than L are rejected.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Block count is {blocks} and block length is {length}.",
                )
            }
        )


class _DpoProvenance(ModeAProvenance):
    """Record the stable loss, response-only inputs, and binary64 precision."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        beta = request.parameters["beta"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "The loss is the derived stable softplus of -z.",
                    "Inputs are response-token log-probabilities, excluding prompt and padding.",
                    "Complete-response log-probabilities are summed without length averaging.",
                    "The reference scores stay fixed.",
                    "Arithmetic is IEEE-754 binary64.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Beta is {beta}.",
                )
            }
        )


class _AffineProvenance(ModeAProvenance):
    """Record ties-to-even rounding, flag semantics, and binary64 precision."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        scale = request.parameters["scale"]
        zero_point = request.parameters["zero_point"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Rounding is round-to-nearest, ties to even, before the zero-point is added.",
                    "outside_interval, clipped_code, and endpoint_code are independent.",
                    "An outside value can round to an endpoint without clipping.",
                    "Arithmetic is IEEE-754 binary64.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Scale is {scale} and zero-point is {zero_point}.",
                )
            }
        )


class _SymmetricProvenance(ModeAProvenance):
    """Record symmetric calibration, tail policy, and binary64 precision."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        bits = request.parameters["bits"]
        group_width = request.parameters["group_width"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "The symmetric code range uses zero-point 0 and Q = 2**(b-1)-1.",
                    "Per-tensor, per-output-channel, and per-group scales are compared.",
                    "A short tail group contains only its real elements and never crosses a row.",
                    "An all-zero block uses scale 1. Rounding is ties to even.",
                    "Calibration rules are derived. Arithmetic is IEEE-754 binary64.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Bit width is {bits} and group width is {group_width}.",
                )
            }
        )


class _GroupedStorageProvenance(ModeAProvenance):
    """Record derived byte layouts, tail policy, and frozen inputs."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        bits = request.parameters["bits"]
        group_width = request.parameters["group_width"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Groups stay inside one row. Both layouts align every group to a byte.",
                    "The short tail stores only real codes. The padded tail reserves full groups.",
                    "Padded code slots are distinct from unused bits added by byte rounding.",
                    "Metadata is one scale and an optional zero-point per group.",
                    "Resolved inputs are frozen by the request digest.",
                    f"Bit width is {bits} and group width is {group_width}.",
                )
            }
        )


class _LayerProvenance(ModeAProvenance):
    """Record the layer-local objective, orientation, and activation split."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "The row-vector convention is Y = X @ W.",
                    "Weight MSE divides by d_in * d_out. Reconstruction error is a squared sum.",
                    "Calibration and held-out results stay separate.",
                    "The trace form keeps off-diagonal Gram terms. Arithmetic is IEEE-754 binary64.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _supplied_latency_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _SuppliedLatencyProvenance(
        evidence_scope="analytical_supplied_latency_summary",
        limitations=(
            "descriptive summary of caller-supplied latency samples",
            _SUPPLIED_FORMULA,
            "C05-W02 and Code 5.2.py supply the summary conventions.",
            "Durations are seconds per call. Accumulation is a stable binary64 sum.",
            "Nearest-rank p95 keeps every sample. The rank is one-based.",
            *assumptions,
        ),
    )


class _SuppliedLatencyProvenance(ModeAProvenance):
    """Record caller-supplied samples, units, and the percentile convention."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Samples are caller-supplied durations in seconds per call.",
                    "Numeric precision is IEEE-754 binary64.",
                    "Nearest-rank p95 uses rank = (95*n + 99) // 100.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _bucket_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _BucketProvenance(
        evidence_scope="analytical_topk_bucketed_kl",
        limitations=(
            "full versus top-k bucketed forward KL",
            _BUCKET_FORMULA,
            "C06-M03 supplies the top-k and residual-bucket references on pages 142 and 150.",
            "Top-k uses descending teacher logits. Exact ties keep the earliest position.",
            "Omitted IDs share one residual bucket. Retained masses are not renormalized.",
            "Losses are natural logarithms, in nats. Arithmetic is IEEE-754 binary64.",
            *assumptions,
        ),
    )


class _BucketProvenance(ModeAProvenance):
    """Record temperature, vocabulary order, and residual aggregation."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        temperature = request.parameters["temperature"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Temperature is {temperature}.",
                    "Vocabulary IDs stay in the supplied order.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _projected_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ProjectedProvenance(
        evidence_scope="analytical_projected_hidden_state_matching",
        limitations=(
            "projected hidden-state matching",
            _PROJECTED_FORMULA,
            "C06-M04, pages 144-147, and Code 6.2.py, pages 152-154, supply the hidden-state loss.",
            "The mask is unshifted. Feature-axis LayerNorm uses population variance.",
            "Arithmetic is IEEE-754 binary64.",
            *assumptions,
        ),
    )


class _ProjectedProvenance(ModeAProvenance):
    """Record projection orientation, epsilon, and the active-row reduction."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        epsilon = request.parameters["epsilon"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Epsilon is {epsilon}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _lora_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _LoraProvenance(
        evidence_scope="analytical_lora_forward_merge_equivalence",
        limitations=(
            "LoRA forward and merge equivalence",
            _LORA_FORMULA,
            "C07-M01, pages 165-166, counts parameters. C07-M02 section 2, pages 168-173, supplies the algebra.",
            "A is [r, d_in] and B is [d_out, r]. scale = alpha/r.",
            "Evaluation is bias-free and uses row batches. Arithmetic is IEEE-754 binary64.",
            *assumptions,
        ),
    )


class _LoraProvenance(ModeAProvenance):
    """Record rank, scale, and the frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        alpha = request.parameters["alpha"]
        rank = request.parameters["rank"]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Alpha is {alpha} and rank is {rank}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _weighted_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _WeightedProvenance(
        evidence_scope="analytical_weighted_lora_composition",
        limitations=(
            "weighted composition of two LoRA adapters",
            _WEIGHTED_FORMULA,
            "C07-M08 is page 175. Chapter 7 section 4 is pages 174-176. Figure 7.5 is illustrative context for section 4, pages 174-176.",
            "A is [r, d_in] and B is [d_out, r]. Coefficients are signed.",
            "DeltaW sums the scaled updates. Delta_concat uses scaled B columns and stacked A rows.",
            "rank_bound = min(d_in, d_out, r_1+r_2). Arithmetic is IEEE-754 binary64.",
            *assumptions,
        ),
    )


class _WeightedProvenance(ModeAProvenance):
    """Record both ranks, scales, and signed coefficients."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Ranks are {parameters['rank_1']} and {parameters['rank_2']}.",
                    f"Alpha values are {parameters['alpha_1']} and {parameters['alpha_2']}.",
                    f"Coefficients are {parameters['coefficient_1']} and {parameters['coefficient_2']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


_CAPABILITY_FORMULA = (
    "difference_i = adapted_i - base_i. "
    "For base_i > 0, retention_i = 100 * adapted_i / base_i and tiny_baseline_i = base_i < tiny_threshold. "
    "For base_i <= 0, retention is unavailable with reason nonpositive_baseline. "
    "mean_retention is the arithmetic mean of every available retention. "
    "target_gain = adapted_target - base_target. Gates use >= and overall_pass requires every gate."
)


def _capability_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _CapabilityProvenance(
        evidence_scope="analytical_capability_retention_gates",
        limitations=(
            "capability retention percentages and acceptance gates",
            _CAPABILITY_FORMULA,
            "Each matched score uses one higher-is-better metric with a meaningful zero.",
            "C07-M10 and Chapter 7 section 5 are pages 177-179. Figure 7.6 is page 179.",
            "Available retentions include tiny baselines, signed ratios, and ratios above 100.",
            "Target and retention thresholds are inclusive. A tiny baseline uses a strict less-than.",
            "Arithmetic is IEEE-754 binary64.",
            *assumptions,
        ),
    )


class _CapabilityProvenance(ModeAProvenance):
    """Record the metric convention, thresholds, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Tiny threshold is {parameters['tiny_threshold']}.",
                    (
                        "Minimum target gain is "
                        f"{parameters['minimum_target_gain']} and minimum retention is "
                        f"{parameters['minimum_retention']}."
                    ),
                    f"Required behavior is {parameters['required_behavior']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _listed(items: tuple[str, ...]) -> str:
    return ",".join(items) if items else "none"


def _lineage_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _LineageProvenance(
        evidence_scope="registry_lineage",
        limitations=(
            "synthetic registry lineage",
            "C13-A03 and C13-A04 cite Chapter 13 section 2, pages 306-309.",
            "Code 13.1.yaml is pages 307-308.",
            "Multiple parents, deterministic topological ordering, and the synthetic fixture are supplementary.",
            *assumptions,
        ),
    )


class _LineageProvenance(ModeAProvenance):
    """Record the synthetic graph and its frozen topological lineage."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.registry_lineage import (
            evaluate_registry_lineage,
            lineage_evidence,
        )

        provenance = super().build(experiment, request)
        lineage = evaluate_registry_lineage(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Artifact count is {lineage.artifact_count}.",
                    f"Edge count is {lineage.edge_count}.",
                    f"Ancestor count is {lineage.ancestor_count}.",
                    f"Topological order is {','.join(lineage.order)}.",
                    f"Direct parents are {_listed(lineage.direct_parents)}.",
                    f"Ancestors are {_listed(lineage.ancestors)}.",
                    f"Lineage evidence is {lineage_evidence(lineage)}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _aggregation_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _AggregationProvenance(
        evidence_scope="finite_indexed_aggregation",
        limitations=(
            "synthetic finite indexed aggregation",
            "AA-M07 and AA-M08 are pages 452-454.",
            "The finite integer bounds, zero-based indices, and tie handling are supplementary.",
            *assumptions,
        ),
    )


class _AggregationProvenance(ModeAProvenance):
    """Record one indexed aggregate without dropping tied indices."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.finite_indexed_aggregation import (
            evaluate_indexed_aggregation,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_indexed_aggregation(request.parameters)
        if scored.minimum is None or scored.argmin is None or scored.argmax is None:
            extrema = "Extrema are unavailable."
        else:
            minima = ",".join(str(index) for index in scored.argmin)
            maxima = ",".join(str(index) for index in scored.argmax)
            extrema = f"Minimum is {scored.minimum} at {minima}. Maximum is {scored.maximum} at {maxima}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Sum is {scored.total}.",
                    f"Product is {scored.product}.",
                    extrema,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _matrix_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _MatrixProvenance(
        evidence_scope="rectangular_matrix_product",
        limitations=(
            "synthetic rectangular matrix product",
            "AB-M10, Appendix B section 5, is pages 483-489.",
            "Figure B.1 is page 484.",
            "AB-E01 is pages 490-491.",
            "The attribution, numeric bounds, evidence ordering, and operation counts are supplementary.",
            *assumptions,
        ),
    )


class _MatrixProvenance(ModeAProvenance):
    """Record one exact product and the direct operation counts."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.rectangular_matrix_product import (
            evaluate_rectangular_product,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_rectangular_product(request.parameters)
        shown = ";".join(",".join(str(item) for item in row) for row in scored.product)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Output is {shown}.",
                    f"Multiplications are {scored.multiplication_count}.",
                    f"Additions are {scored.addition_count}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _linear_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _LinearProvenance(
        evidence_scope="linear_map_basis_and_probes",
        limitations=(
            "synthetic linear map basis and probes",
            "AB-M03, Appendix B, is pages 473-476.",
            "The matrix example is page 474.",
            "AB-M06 is pages 477-479.",
            "AB-E02 is the supplementary numerical fixture derived from that source matrix.",
            "The finite bounds and evidence ordering are supplementary.",
            *assumptions,
        ),
    )


class _LinearProvenance(ModeAProvenance):
    """Record both reconstructions without collapsing them."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.linear_map_basis_and_probes import (
            evaluate_linear_map,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_linear_map(request.parameters)
        basis = ";".join(",".join(str(item) for item in row) for row in scored.basis_output)
        probed = ";".join(",".join(str(item) for item in row) for row in scored.probe_output)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Basis output is {basis}.",
                    f"Probe output is {probed}.",
                    "The constructions agree." if scored.agreement == 1 else "The constructions differ.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _image_kernel_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ImageKernelProvenance(
        evidence_scope="linear_map_image_and_kernel",
        limitations=(
            "synthetic linear map image and kernel",
            "AB-M03 and AB-M04, Appendix B, are pages 473-476.",
            "The matrix example is page 474.",
            "The exact rational algorithm, basis convention, and finite bounds are supplementary.",
            *assumptions,
        ),
    )


class _ImageKernelProvenance(ModeAProvenance):
    """Record the rational image and kernel without collapsing either basis."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.linear_map_image_and_kernel import (
            evaluate_image_kernel,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_image_kernel(request.parameters)
        image = _rational_basis(scored.image_basis)
        kernel = _rational_basis(scored.kernel_basis)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Rank is {scored.rank}. Nullity is {scored.nullity}.",
                    f"Image basis is {image}.",
                    f"Kernel basis is {kernel}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _rational_basis(basis: tuple[tuple[tuple[int, int], ...], ...]) -> str:
    if not basis:
        return "empty"
    rows = []
    for row in basis:
        rows.append(",".join(f"{numerator}/{denominator}" for numerator, denominator in row))
    return ";".join(rows)


def _projection_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ProjectionProvenance(
        evidence_scope="vector_projection_and_residual",
        limitations=(
            "synthetic vector projection and residual",
            "AB-M07 and AB-M08, Appendix B section 4, are pages 479-482.",
            "The finite input bounds, rational evidence, and residual checks are supplementary.",
            "Floating comparisons of the signed component use tolerance 1e-12.",
            *assumptions,
        ),
    )


class _ProjectionProvenance(ModeAProvenance):
    """Record the exact projection and the finite signed component."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.vector_projection_and_residual import (
            evaluate_vector_projection,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_vector_projection(request.parameters)
        projection = ",".join(f"{num}/{den}" for num, den in scored.projection)
        residual = ",".join(f"{num}/{den}" for num, den in scored.residual)
        coefficient = f"{scored.coefficient[0]}/{scored.coefficient[1]}"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Dot product is {scored.dot_product}. Squared norm is {scored.squared_norm}.",
                    f"Coefficient is {coefficient}.",
                    f"Projection is {projection}.",
                    f"Residual is {residual}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _ledger_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _LedgerProvenance(
        evidence_scope="qkv_projection_shape_ledger",
        limitations=(
            "synthetic QKV projection shape ledger",
            "AB-A01, Appendix B, is pages 486-489.",
            "Figure B.2 is page 488.",
            "AB-M11 is page 489.",
            "The finite bounds, exact integer fixture, and reporting order are supplementary.",
            "Raw scores stop before scaling, masking, softmax, and value aggregation.",
            *assumptions,
        ),
    )


class _LedgerProvenance(ModeAProvenance):
    """Record the ordered shapes and the raw score matrix."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.qkv_projection_shape_ledger import (
            evaluate_qkv_ledger,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_qkv_ledger(request.parameters)
        shapes = "|".join(f"{rows}x{cols}" for rows, cols in scored.shapes)
        scores = ";".join(",".join(str(item) for item in row) for row in scored.scores)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Shape ledger is {shapes}.",
                    f"Scores are {scores}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _categorical_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _CategoricalProvenance(
        evidence_scope="categorical_distribution_and_event_mass",
        limitations=(
            "synthetic categorical distribution and event mass",
            "AC-M02, Appendix C section 1, is pages 500-502.",
            "Figure C.1 is page 502.",
            "The basis-point encoding, caps, event aggregation, and evidence ordering are supplementary.",
            "The diagnostic performs no sampling, conditioning, or normalization.",
            *assumptions,
        ),
    )


class _CategoricalProvenance(ModeAProvenance):
    """Record the supplied masses without resampling them."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.categorical_distribution_and_event_mass import (
            evaluate_categorical_mass,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_categorical_mass(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Target mass is {scored.target_mass_bps}/10000.",
                    f"Event mass is {scored.event_mass_bps}/10000.",
                    f"Complement mass is {scored.complement_mass_bps}/10000.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _joint_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _JointProvenance(
        evidence_scope="joint_marginal_and_conditional_mass",
        limitations=(
            "synthetic joint marginal and conditional mass",
            "AC-M03 and AC-M05, Appendix C section 2, are pages 502-505.",
            "The basis-point encoding, caps, exact rational reporting, and the explicit zero-marginal state are supplementary.",
            "The diagnostic derives marginals and Y given X with no independence assumption.",
            *assumptions,
        ),
    )


class _JointProvenance(ModeAProvenance):
    """Record exact conditional rows, including a zero X marginal."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.joint_marginal_and_conditional_mass import (
            evaluate_joint_mass,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_joint_mass(request.parameters)
        shown = scored.evidence.rsplit("|", 1)[-1]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"X marginals are {','.join(str(item) for item in scored.x_marginals_bps)}.",
                    f"Y marginals are {','.join(str(item) for item in scored.y_marginals_bps)}.",
                    f"Conditionals are {shown}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _moments_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _MomentsProvenance(
        evidence_scope="population_and_weighted_moments",
        limitations=(
            "synthetic population and weighted moments",
            "AC-M06 and AC-M07, Appendix C section 3, are pages 505-506.",
            "The finite input caps, basis-point encoding, reduced rational reporting, and side-by-side comparison are supplementary.",
            "Population statistics weight each observation once and divide by N.",
            "Distribution statistics weight each observation by its basis-point mass over 10000.",
            "Variance is in squared input units.",
            "Floating comparisons of the standard deviation use absolute and relative tolerance 1e-12.",
            *assumptions,
        ),
    )


class _MomentsProvenance(ModeAProvenance):
    """Record both moment summaries without resampling the observations."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.population_and_weighted_moments import (
            evaluate_population_moments,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_population_moments(request.parameters)
        population = f"{scored.population_mean[0]}/{scored.population_mean[1]}"
        population_variance = f"{scored.population_variance[0]}/{scored.population_variance[1]}"
        distribution = f"{scored.distribution_mean[0]}/{scored.distribution_mean[1]}"
        distribution_variance = (
            f"{scored.distribution_variance[0]}/{scored.distribution_variance[1]}"
        )
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Population mean is {population}.",
                    f"Population variance is {population_variance}.",
                    f"Distribution mean is {distribution}.",
                    f"Distribution variance is {distribution_variance}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _information_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _InformationProvenance(
        evidence_scope="categorical_information_measures",
        limitations=(
            "synthetic categorical information measures",
            "AC-M08, Appendix C section 4, is pages 506-507.",
            "AC-M09 through AC-M11, Appendix C section 5, are pages 507-510.",
            "Figure C.4 is page 508. Figure C.5 is page 510.",
            "The basis-point encoding, caps, reporting order, and typed positive-infinity evidence are supplementary.",
            "Measures use natural logarithms and are reported in nats.",
            "Zero-weight terms are skipped before a logarithm. There is no smoothing or clipping.",
            "Finite comparisons use absolute and relative tolerance 1e-12.",
            *assumptions,
        ),
    )


class _InformationProvenance(ModeAProvenance):
    """Record finite nats and typed positive infinity without smoothing."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.categorical_information_measures import (
            evaluate_information_measures,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_information_measures(request.parameters)
        shown = scored.evidence.split("|", 2)[-1]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Information measures are {shown}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _softmax_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _SoftmaxProvenance(
        evidence_scope="temperature_softmax_and_greedy",
        limitations=(
            "synthetic temperature softmax and greedy selection",
            "AC-M12 through AC-M14, Appendix C section 6 and section 7, are pages 510-512.",
            "Figure C.6 is page 512.",
            "The input caps, thousandth-unit temperature encoding, binary64 underflow evidence, and first-declared greedy tie-breaking are supplementary.",
            "The diagnostic normalizes and selects greedily without sampling.",
            "Floating comparisons use absolute and relative tolerance 1e-12.",
            *assumptions,
        ),
    )


class _SoftmaxProvenance(ModeAProvenance):
    """Record finite log probabilities, including binary64 underflow."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.temperature_softmax_and_greedy import (
            evaluate_temperature_softmax,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_temperature_softmax(request.parameters)
        underflow = "empty" if not scored.underflow_ids else ",".join(
            str(item) for item in scored.underflow_ids
        )
        logs = ";".join(str(item) for item in scored.log_probabilities)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Temperature is {scored.temperature}.",
                    f"Greedy id is {scored.greedy_id}.",
                    f"Underflow ids are {underflow}.",
                    f"Log probabilities are {logs}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _factorization_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _FactorizationProvenance(
        evidence_scope="autoregressive_sequence_factorization",
        limitations=(
            "synthetic autoregressive sequence factorization",
            "AC-M15 and AC-M16, Appendix C section 8, are pages 512-514.",
            "The input caps, basis-point encoding, an empty initial prefix, exact fraction reporting, and explicit score masking are supplementary.",
            "The caller supplies one conditional row for each observed prefix.",
            "The diagnostic evaluates that fixed sequence without generating rows or sampling.",
            "Finite logarithms use absolute and relative tolerance 1e-12.",
            *assumptions,
        ),
    )


class _FactorizationProvenance(ModeAProvenance):
    """Record exact fractions and tagged logarithms without sampling."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.autoregressive_sequence_factorization import (
            evaluate_sequence_factorization,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_sequence_factorization(request.parameters)
        full = f"{scored.full_probability[0]}/{scored.full_probability[1]}"
        selected = f"{scored.scored_probability[0]}/{scored.scored_probability[1]}"
        full_state = scored.full_log_reason or "finite"
        mean_state = scored.mean_nll_reason or "finite"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Full probability is {full}.",
                    f"Scored probability is {selected}.",
                    f"Full log state is {full_state}.",
                    f"Mean state is {mean_state}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _rotation_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _RotationProvenance(
        evidence_scope="planar_rotation_equivalence",
        limitations=(
            "synthetic planar rotation equivalence",
            "AA-M12 through AA-M14 are pages 455-461.",
            "Solved exercise 7 is pages 463-464.",
            "The numeric bounds, degree input, and tolerances are supplementary.",
            "Floating comparisons use absolute and relative tolerance 1e-12.",
            *assumptions,
        ),
    )


class _RotationProvenance(ModeAProvenance):
    """Record one plane rotation without changing the supplied vector."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.planar_rotation_equivalence import (
            evaluate_planar_rotation,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_planar_rotation(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Signed angle is {scored.angle_deg}.",
                    f"Input vector is {scored.input_x},{scored.input_y}.",
                    "The matrix and complex rotations agree.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _vector_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _VectorProvenance(
        evidence_scope="vector_distance_and_angle",
        limitations=(
            "synthetic vector distance and angle",
            "AA-M09 and AA-M10 are pages 452-455.",
            (
                "The integer bounds, zero-vector representation, and numerical "
                "tolerances are supplementary."
            ),
            "Floating comparisons use absolute tolerance 1e-12.",
            *assumptions,
        ),
    )


class _VectorProvenance(ModeAProvenance):
    """Record one vector pair without changing its coordinates."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.vector_distance_and_angle import (
            evaluate_vector_distance,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_vector_distance(request.parameters)
        if scored.cosine is None:
            cosine = "Cosine is unavailable."
        else:
            cosine = f"Cosine is {scored.cosine}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Dot product is {scored.dot_product}.",
                    f"Squared distance is {scored.distance_squared}.",
                    cosine,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _sets_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _SetsProvenance(
        evidence_scope="finite_set_operations",
        limitations=(
            "synthetic finite set operations",
            "AA-M02, AA-M03, and AA-M04 are pages 443-447.",
            "The integer domain, bounds, and deterministic reporting order are supplementary.",
            *assumptions,
        ),
    )


class _SetsProvenance(ModeAProvenance):
    """Record one finite universe without symbolic parsing."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.finite_set_operations import evaluate_finite_sets

        provenance = super().build(experiment, request)
        scored = evaluate_finite_sets(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Union cardinality is {len(scored.union_values)}.",
                    f"Intersection cardinality is {len(scored.intersection_values)}.",
                    f"Product cardinality is {len(scored.product_pairs)}.",
                    f"Set equality is {scored.sets_equal}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _mapping_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _MappingProvenance(
        evidence_scope="finite_mapping_properties",
        limitations=(
            "synthetic finite mapping classification",
            "AA-M05 and AA-M06 are pages 447-452.",
            "Figures A.2-A.5 are pages 448-451.",
            (
                "The strict input bounds, ordered reporting, and typed unavailable "
                "outcomes are supplementary."
            ),
            *assumptions,
        ),
    )


class _MappingProvenance(ModeAProvenance):
    """Record one finite relation without symbolic parsing."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.finite_mapping_properties import (
            evaluate_finite_mapping,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_finite_mapping(request.parameters)
        if scored.is_function:
            properties = (
                f"Injective is {scored.injective}, surjective is {scored.surjective}, "
                f"and bijective is {scored.bijective}."
            )
        else:
            properties = "Function properties are unavailable."
        if scored.inverse_pairs is None:
            inverse = "Inverse is absent."
        elif not scored.inverse_pairs:
            inverse = "Inverse is empty."
        else:
            shown = ";".join(f"{left},{right}" for left, right in scored.inverse_pairs)
            inverse = f"Inverse is {shown}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    properties,
                    inverse,
                    f"Evidence is {scored.evidence}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _hardware_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _HardwareProvenance(
        evidence_scope="hardware_cost_tradeoff",
        limitations=(
            "synthetic hardware cost tradeoff",
            "C18-M07 is page 431.",
            "The solved exercise is page 437.",
            (
                "The integer encoding, bounds, admissibility flag, Pareto frontier, "
                "and tie rule are supplementary."
            ),
            *assumptions,
        ),
    )


class _HardwareProvenance(ModeAProvenance):
    """Record one fixture comparison without measuring hardware."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.hardware_cost_tradeoff import (
            evaluate_hardware_tradeoff,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_hardware_tradeoff(request.parameters)
        if scored.selected_objective is None:
            shown = "Selection is unavailable."
        else:
            shown = f"Selection is {scored.selected_id} at {scored.selected_objective}."
        frontier = ",".join(scored.frontier_ids) if scored.frontier_ids else "empty"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Status is {scored.status}.",
                    f"Frontier is {frontier}.",
                    shown,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _proxy_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ProxyProvenance(
        evidence_scope="team_latency_proxy",
        limitations=(
            "synthetic team latency proxy",
            "C18-M06 is page 428.",
            "The solved exercise is page 437.",
            "Agent processing fully overlaps.",
            "Supplied communication intervals are serialized and counted once.",
            "The typed fields, bounds, and handling of ties are supplementary.",
            *assumptions,
        ),
    )


class _ProxyProvenance(ModeAProvenance):
    """Record one accounting estimate without scheduling agents."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.team_latency_proxy import evaluate_team_latency

        provenance = super().build(experiment, request)
        scored = evaluate_team_latency(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Maximum processing is {scored.max_processing_ms} ms.",
                    f"Communication sum is {scored.communication_sum_ms} ms.",
                    f"Team latency is {scored.team_latency_ms} ms.",
                    f"Tied agents are {','.join(scored.tied_ids)}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _validation_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ValidationProvenance(
        evidence_scope="bounded_proposal_validation",
        limitations=(
            "synthetic bounded proposal validation",
            "C18-M05 and Figure 18.3 are pages 425-427.",
            "Chapter 18 section 3 is pages 425-427.",
            "C18-A03 and Code 18.2.py are page 427.",
            (
                "The domains, feedback codes, trace, and exhaustion "
                "representation are supplementary."
            ),
            *assumptions,
        ),
    )


class _ValidationProvenance(ModeAProvenance):
    """Record one symbolic proposal trace without calling a model."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.bounded_proposal_validation import (
            evaluate_proposal_validation,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_proposal_validation(request.parameters)
        if scored.selected_value is None:
            shown = "Selection is unavailable."
        else:
            shown = f"Selection is {scored.selected_value}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Status is {scored.status}.",
                    f"Attempt count is {scored.attempt_count}.",
                    f"Rejection count is {scored.rejection_count}.",
                    shown,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _routing_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _RoutingProvenance(
        evidence_scope="constrained_route_selection",
        limitations=(
            "synthetic constrained route selection",
            "C18-M02 is page 421.",
            "C18-M04 is page 423.",
            "The worked routing example is page 437.",
            (
                "The integer units, availability and locality flags, bounds, and "
                "declaration-order tie resolution are supplementary."
            ),
            *assumptions,
        ),
    )


class _RoutingProvenance(ModeAProvenance):
    """Record one fixture selection without dispatching a route."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.constrained_route_selection import (
            evaluate_route_selection,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_route_selection(request.parameters)
        if scored.selected_quality is None:
            shown = "Quality is unavailable."
            chosen = "Selected route is absent."
        else:
            shown = f"Quality is {scored.selected_quality}."
            chosen = f"Selected route is {scored.selected_id}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Status is {scored.status}.",
                    f"Feasible count is {scored.feasible_count}.",
                    chosen,
                    shown,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _utility_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _UtilityProvenance(
        evidence_scope="utility_per_joule",
        limitations=(
            "synthetic utility per joule",
            "C18-M01 is pages 419-422.",
            "Chapter 18 section 1 is pages 419-422.",
            "The solved exercise is pages 436-437.",
            "The integer encoding, bounds, and zero-energy representation are supplementary.",
            *assumptions,
        ),
    )


class _UtilityProvenance(ModeAProvenance):
    """Record one synthetic efficiency without measuring a device."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.utility_per_joule import evaluate_utility_per_joule

        provenance = super().build(experiment, request)
        scored = evaluate_utility_per_joule(request.parameters)
        if scored.utility_per_joule is None:
            shown = "Utility per joule is unavailable."
        else:
            shown = f"Utility per joule is {scored.utility_per_joule} 1/J."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Utility is {scored.utility}.",
                    f"Energy is {scored.energy_j} J.",
                    f"Energy is {scored.energy_uj} uJ.",
                    shown,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _penalized_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _PenalizedProvenance(
        evidence_scope="latency_penalized_episode_score",
        limitations=(
            "synthetic latency-penalized episode score",
            "C17-A08 and Code 17.1.py are pages 411-412.",
            "C17-M06 is pages 412-413.",
            (
                "The integer representation, bounds, and independent "
                "mandatory-constraint flag are supplementary."
            ),
            *assumptions,
        ),
    )


class _PenalizedProvenance(ModeAProvenance):
    """Record one diagnostic score without running an episode."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.latency_penalized_episode_score import (
            evaluate_penalized_score,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_penalized_score(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Status is {scored.status}.",
                    f"Score is {scored.diagnostic_score}.",
                    f"Numerator is {scored.numerator}.",
                    f"Denominator is {scored.denominator}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _episode_success_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _EpisodeSuccessProvenance(
        evidence_scope="weighted_episode_success",
        limitations=(
            "synthetic weighted episode success",
            "C17-M07 is page 414.",
            "The solved exercise is page 414.",
            (
                "The typed episode representation, input cap, empty-batch contract, "
                "and separate compliance counts are supplementary."
            ),
            *assumptions,
        ),
    )


class _EpisodeSuccessProvenance(ModeAProvenance):
    """Record one diagnostic rubric without executing episodes."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.weighted_episode_success import (
            evaluate_episode_success,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_episode_success(request.parameters)
        if scored.weighted_success is None:
            weighted = "Weighted success is unavailable."
            full_rate = "Full success rate is unavailable."
        else:
            weighted = f"Weighted success is {scored.weighted_success}."
            full_rate = f"Full success rate is {scored.full_success_rate}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Episode count is {scored.total}.",
                    weighted,
                    full_rate,
                    f"Violation count is {scored.violation_count}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _consistency_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ConsistencyProvenance(
        evidence_scope="repeated_run_consistency",
        limitations=(
            "synthetic repeated-run consistency",
            "C17-M03 is page 408.",
            "The solved exercise is page 415.",
            (
                "The basis-point encoding, caps, canonical pair order, and "
                "insufficient-run representation are supplementary."
            ),
            *assumptions,
        ),
    )


class _ConsistencyProvenance(ModeAProvenance):
    """Record one descriptive group score without running trajectories."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.repeated_run_consistency import (
            evaluate_run_consistency,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_run_consistency(request.parameters)
        if scored.consistency is None:
            shown = "Score is unavailable."
        else:
            shown = f"Score is {scored.consistency}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Task is {scored.task_id}.",
                    f"Run count is {scored.run_count}.",
                    f"Pair count is {scored.pair_count}.",
                    shown,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _retrieval_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _RetrievalProvenance(
        evidence_scope="retrieval_ranking_metrics",
        limitations=(
            "synthetic retrieval ranking metrics",
            "C17-M02 is page 406.",
            "The solved exercise is page 414.",
            (
                "Input caps, the empty-relevance contract, and the shared "
                "MRR cutoff are supplementary."
            ),
            *assumptions,
        ),
    )


class _RetrievalProvenance(ModeAProvenance):
    """Record one cutoff score without running a live retriever."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.retrieval_ranking_metrics import (
            evaluate_ranking_metrics,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_ranking_metrics(request.parameters)
        if any(item is None for item in scored.recall):
            recall = "Recall is unavailable for an empty relevant set."
        else:
            recall = "Every query has a finite recall."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Cutoff is {scored.cutoff}.",
                    f"Query count is {scored.query_count}.",
                    f"MRR is {scored.mean_reciprocal_rank}.",
                    recall,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _adherence_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _AdherenceProvenance(
        evidence_scope="plan_adherence",
        limitations=(
            "synthetic plan adherence",
            "C17-M01 is page 402.",
            (
                "Input caps, empty-trajectory representation, and checkpoint "
                "bookkeeping are supplementary."
            ),
            "The result gives no final task-success verdict.",
            *assumptions,
        ),
    )


class _AdherenceProvenance(ModeAProvenance):
    """Record one fixture score without a task-success verdict."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.plan_adherence import evaluate_plan_adherence

        provenance = super().build(experiment, request)
        scored = evaluate_plan_adherence(request.parameters)
        if scored.adherence is None:
            shown = "Score is unavailable."
        else:
            shown = f"Score is {scored.adherence}."
        missing = ",".join(scored.missing_ids)
        covered = ",".join(scored.covered_ids)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    shown,
                    f"Violations are {scored.violation_count}.",
                    f"Covered checkpoints are {covered or 'absent'}.",
                    f"Missing checkpoints are {missing or 'absent'}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _composite_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _CompositeProvenance(
        evidence_scope="gated_e2e_composite_score",
        limitations=(
            "synthetic gated composite score",
            "C16-M11 is page 390.",
            (
                "The basis-point encoding, caps, exact arithmetic, and "
                "gate-reason ordering are supplementary."
            ),
            "The score does not execute, approve, or authorize a workflow.",
            *assumptions,
        ),
    )


class _CompositeProvenance(ModeAProvenance):
    """Record one diagnostic score without granting admission authority."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.gated_e2e_composite_score import (
            evaluate_composite_score,
        )

        provenance = super().build(experiment, request)
        scored = evaluate_composite_score(request.parameters)
        if scored.failed_gates:
            shown = "Failed gates are " + ",".join(scored.failed_gates) + "."
        else:
            shown = "Failed gates are absent."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Status is {scored.status}.",
                    f"Numerator is {scored.numerator}.",
                    f"Diagnostic score is {scored.diagnostic_score}.",
                    shown,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _etl_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _EtlProvenance(
        evidence_scope="staged_etl_simulation",
        limitations=(
            "synthetic staged ETL simulation",
            "C16-A09, C16-A10, and Code 16.4.py are pages 385-386.",
            (
                "The toy transformation, fixture validation flags, bounds, "
                "and status representation are supplementary."
            ),
            "Staging is fresh in memory and the source is unchanged.",
            *assumptions,
        ),
    )


class _EtlProvenance(ModeAProvenance):
    """Record one staged commit or quarantine without writing the source."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.staged_etl_simulation import evaluate_staged_etl

        provenance = super().build(experiment, request)
        staged = evaluate_staged_etl(request.parameters)
        if staged.committed_values is None:
            shown = "Committed values are absent."
        else:
            values = ",".join(str(value) for value in staged.committed_values)
            shown = f"Committed values are {values}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Status is {staged.status}.",
                    f"Path is {staged.path}.",
                    shown,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _workflow_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _WorkflowProvenance(
        evidence_scope="bounded_workflow_simulation",
        limitations=(
            "synthetic bounded workflow simulation",
            "C16-A03 and Code 16.1.py are pages 376-377.",
            (
                "The logical clock, pre-stage deadline check, pre-execution "
                "budget check, and failure and accounting rules are supplementary."
            ),
            "Each run uses fresh in-memory state.",
            *assumptions,
        ),
    )


class _WorkflowProvenance(ModeAProvenance):
    """Record one logical-clock simulation without a real clock."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.bounded_workflow_simulation import (
            evaluate_bounded_workflow,
        )

        provenance = super().build(experiment, request)
        run = evaluate_bounded_workflow(request.parameters)
        if run.failure_stage is None:
            shown = "Failure fields are absent."
        else:
            shown = f"Failure stage is {run.failure_stage} for {run.failure_reason}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Status is {run.status}.",
                    f"Elapsed ticks are {run.elapsed_ticks}.",
                    f"Spent budget is {run.spent_budget}.",
                    shown,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _selection_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _SelectionProvenance(
        evidence_scope="constrained_policy_selection",
        limitations=(
            "synthetic constrained policy selection",
            "C16-M02 is page 374.",
            (
                "Candidate enumeration, integer units, inclusive limits, "
                "and declaration-order tie resolution are supplementary."
            ),
            "The result is a fixture selection with no execution effect.",
            *assumptions,
        ),
    )


class _SelectionProvenance(ModeAProvenance):
    """Record one fixture selection without executing a policy."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.constrained_policy_selection import (
            evaluate_policy_selection,
        )

        provenance = super().build(experiment, request)
        chosen = evaluate_policy_selection(request.parameters)
        if chosen.selected_id is None:
            shown = "Selected policy is absent."
        else:
            shown = (
                f"Selected policy is {chosen.selected_id} "
                f"with utility {chosen.selected_utility}."
            )
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Feasible count is {chosen.feasible_count}.",
                    shown,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _stage_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _StageProvenance(
        evidence_scope="independent_stage_reliability",
        limitations=(
            "independent required stages with no recovery",
            "C16-M01 is page 373.",
            "The solved exercise is page 391.",
            "The basis-point encoding, caps, and exact representation are supplementary.",
            "Successes are independent. There is no recovery.",
            *assumptions,
        ),
    )


class _StageProvenance(ModeAProvenance):
    """Record one analytical path probability without a live workflow."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.independent_stage_reliability import (
            evaluate_stage_reliability,
        )

        provenance = super().build(experiment, request)
        path = evaluate_stage_reliability(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Numerator is {path.numerator}.",
                    f"Denominator is {path.denominator}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _authority_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _AuthorityProvenance(
        evidence_scope="context_authority_gate",
        limitations=(
            "metadata-only context authority classification",
            "C15-A03, C15-A04, and Chapter 15 section 2 are pages 352-355.",
            "Figure 15.2 is page 354.",
            "The fixture labels, relevance flag, and decision rules are supplementary.",
            "Relevance does not grant instruction authority.",
            *assumptions,
        ),
    )


class _AuthorityProvenance(ModeAProvenance):
    """Record fixture classifications without an execution decision."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.context_authority_gate import evaluate_context_authority

        provenance = super().build(experiment, request)
        gate = evaluate_context_authority(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Decision counts are {','.join(str(count) for count in gate.counts)}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _slice_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _SliceProvenance(
        evidence_scope="slice_error_rate_comparison",
        limitations=(
            "synthetic non-overlapping slice error rates",
            "C15-A08, C15-A09, and Chapter 15 section 5 are pages 361-362.",
            "The count bounds, pooled rate, and rate spread are supplementary.",
            "The results describe the supplied fixture only.",
            *assumptions,
        ),
    )


class _SliceProvenance(ModeAProvenance):
    """Record one slice comparison without a live measurement."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.slice_error_rate_comparison import (
            evaluate_slice_error_rates,
        )

        provenance = super().build(experiment, request)
        compared = evaluate_slice_error_rates(request.parameters)
        if compared.pooled_rate is None:
            pooled = "Pooled rate is unavailable: zero_total_sample_count."
        else:
            pooled = f"Pooled rate is {compared.pooled_rate}."
        if compared.spread is None:
            spread = "Rate spread is unavailable: insufficient_nonempty_slices."
        else:
            spread = f"Rate spread is {compared.spread}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Pooled counts are {compared.pooled_errors}/{compared.pooled_samples}.",
                    pooled,
                    spread,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _violation_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ViolationProvenance(
        evidence_scope="schema_violation_rate",
        limitations=(
            "synthetic schema-violation rate for one reporting window",
            "C15-M02 is page 357.",
            "The solved exercise is page 366.",
            "The cap and empty-window representation are supplementary.",
            (
                "Each generated response is counted once. "
                "A structurally rejected response is included in both counts."
            ),
            *assumptions,
        ),
    )


class _ViolationProvenance(ModeAProvenance):
    """Record one window rate without a live validator."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.schema_violation_rate import evaluate_schema_violation

        provenance = super().build(experiment, request)
        window = evaluate_schema_violation(request.parameters)
        if window.rate is None:
            shown = "Rate is unavailable: zero_total_responses."
        else:
            shown = f"Rate is {window.rate}."
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Total responses are {window.total_responses}.",
                    f"Invalid responses are {window.invalid_responses}.",
                    shown,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _risk_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _RiskProvenance(
        evidence_scope="expected_additive_risk",
        limitations=(
            "synthetic additive failure-mode loss",
            "C15-M01 is page 352.",
            (
                "The integer basis-point representation and exact accounting "
                "are supplementary."
            ),
            "Losses add when events co-occur.",
            *assumptions,
        ),
    )


class _RiskProvenance(ModeAProvenance):
    """Record a synthetic additive loss without a live risk assessment."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.expected_additive_risk import (
            evaluate_expected_risk,
        )

        provenance = super().build(experiment, request)
        risk = evaluate_expected_risk(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Numerator is {risk.numerator}.",
                    f"Expected loss is {risk.expected_loss}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _ticket_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _TicketProvenance(
        evidence_scope="ticket_action_review_gate",
        limitations=(
            "synthetic ticket-action review",
            "C15-A07 and Code 15.1.py are page 359.",
            "C15-A04 is pages 352-355.",
            (
                "The fixed ticket, role policy, bound review fixture, "
                "and outcome codes are supplementary."
            ),
            *assumptions,
        ),
    )


class _TicketProvenance(ModeAProvenance):
    """Record a synthetic ticket decision without a live approval service."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.ticket_action_review_gate import (
            evaluate_ticket_action,
        )

        provenance = super().build(experiment, request)
        review = evaluate_ticket_action(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Decision is {review.decision}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _batch_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _BatchProvenance(
        evidence_scope="continuous_batching_simulation",
        limitations=(
            "logical-tick FIFO continuous batching",
            "C14-A05 and Chapter 14 section 4 are pages 336-338.",
            "The FIFO policy, logical ticks, fixed slot cap, and one-token-per-active-request rule are supplementary.",
            "Completed requests free their slots for the next tick.",
            *assumptions,
        ),
    )


class _BatchProvenance(ModeAProvenance):
    """Record a logical batch without a real scheduler or clock."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.continuous_batching_simulation import (
            evaluate_continuous_batching,
        )

        provenance = super().build(experiment, request)
        batch = evaluate_continuous_batching(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Emitted tokens are {batch.total_emitted}.",
                    f"Peak active count is {batch.peak_active}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _memory_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _MemoryProvenance(
        evidence_scope="memory_domain_capacity",
        limitations=(
            "synthetic host and device capacity accounting",
            "C14-M04 is page 338.",
            "The fixed host RAM and device VRAM fixture, integer MiB accounting, and identical per-sequence costs are supplementary.",
            "The two memory budgets are independent.",
            *assumptions,
        ),
    )


class _MemoryProvenance(ModeAProvenance):
    """Record synthetic MiB accounting without allocating hardware."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.memory_domain_capacity import evaluate_memory_domain

        provenance = super().build(experiment, request)
        capacity = evaluate_memory_domain(request.parameters)
        limit = (
            "The shared sequence limit is unavailable."
            if capacity.sequence_limit is None
            else f"The shared sequence limit is {capacity.sequence_limit}."
        )
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Decision is {capacity.decision}.",
                    limit,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _throughput_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ThroughputProvenance(
        evidence_scope="windowed_token_throughput",
        limitations=(
            "synthetic windowed token throughput",
            "C14-M03 is page 337.",
            "The half-open observation window, timestamp fixtures, and per-request counts are supplementary.",
            "Each timestamp denotes one synthetic output token emission.",
            *assumptions,
        ),
    )


class _ThroughputProvenance(ModeAProvenance):
    """Record supplied window counts without a live stream or clock."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.windowed_token_throughput import (
            evaluate_windowed_throughput,
        )

        provenance = super().build(experiment, request)
        throughput = evaluate_windowed_throughput(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Token count is {throughput.token_count}.",
                    f"Rate is {throughput.tokens_per_second} tokens/s.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _stream_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _StreamProvenance(
        evidence_scope="synthetic_stream_metrics",
        limitations=(
            "synthetic stream counts and token timings",
            "C14-M01 is pages 331-332.",
            "Figure 14.4 is page 336.",
            "C14-A08 and Code 14.1.py are pages 341-342.",
            "The typed event fixture and token-specific metrics are supplementary.",
            "Each event denotes one nonempty transport line.",
            *assumptions,
        ),
    )


class _StreamProvenance(ModeAProvenance):
    """Record supplied stream timings without a live clock or serving claim."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.synthetic_stream_metrics import (
            evaluate_synthetic_stream,
        )

        provenance = super().build(experiment, request)
        stream = evaluate_synthetic_stream(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Lines are {stream.line_count} and tokens are {stream.token_count}.",
                    f"Close duration is {stream.close_duration} ms.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _feedback_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _FeedbackProvenance(
        evidence_scope="feedback_coverage_drift",
        limitations=(
            "synthetic feedback coverage and observed-binary drift",
            "C13-A12 and Code 13.3.py are page 320.",
            "C13-A13 compares drift on page 320.",
            "Aggregate fixture inputs and total variation on observed binary feedback are supplementary.",
            "Pending contributes only to the window total.",
            *assumptions,
        ),
    )


class _FeedbackProvenance(ModeAProvenance):
    """Record synthetic coverage and total variation without a ground-truth claim."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.feedback_coverage_drift import (
            evaluate_feedback_coverage,
        )

        provenance = super().build(experiment, request)
        coverage = evaluate_feedback_coverage(request.parameters)
        distance = (
            "Total variation is unavailable."
            if coverage.total_variation is None
            else f"Total variation numerator is {coverage.tv_numerator} over {coverage.tv_denominator}."
        )
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    distance,
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _canary_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _CanaryProvenance(
        evidence_scope="canary_promotion_simulation",
        limitations=(
            "simulated canary promotion",
            "C13-A05 is page 309.",
            "C13-A10 and Figure 13.6 are page 317.",
            "The staged evidence contract, decision codes, and rollback-readiness fixture are supplementary.",
            "Every decision is simulated.",
            *assumptions,
        ),
    )


class _CanaryProvenance(ModeAProvenance):
    """Record the simulated decision without treating it as a deployment."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.canary_promotion_simulation import (
            evaluate_canary_promotion,
        )

        provenance = super().build(experiment, request)
        canary = evaluate_canary_promotion(request.parameters)
        selected = (
            f"Selected build is {canary.selected_build}."
            if canary.selected_build
            else "No build is selected."
        )
        blocking = canary.blocking_stage if canary.blocking_stage else "none"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Decision is {canary.decision}.",
                    selected,
                    f"Blocking stage is {blocking}.",
                    f"Evaluated stages are {','.join(canary.evaluated_stages) or 'none'}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _acceptance_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _AcceptanceProvenance(
        evidence_scope="release_acceptance_gate",
        limitations=(
            "synthetic release acceptance gate",
            "C13-M02 and Figure 13.2 are page 306.",
            "PC-306 clarifies the synthetic cost budget.",
            "The Chapter 13 exercise is page 321.",
            "The fixed metric contract, inclusive comparisons, and the decision codes are supplementary.",
            *assumptions,
        ),
    )


class _AcceptanceProvenance(ModeAProvenance):
    """Record the ordered gates and the review decision."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.release_acceptance_gate import (
            evaluate_release_acceptance,
        )

        provenance = super().build(experiment, request)
        acceptance = evaluate_release_acceptance(request.parameters)
        failed = ",".join(acceptance.failed_ids) if acceptance.failed_ids else "none"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Decision is {acceptance.decision}.",
                    f"Failed gates are {failed}.",
                    f"Gate evidence is {acceptance.evidence}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _review_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ReviewProvenance(
        evidence_scope="retraining_review_trigger",
        limitations=(
            "synthetic retraining review trigger",
            "C13-M04 and Chapter 13 section 4 are page 313.",
            "Integer basis points, normalized weights, the inclusive threshold, and the decision codes are supplementary.",
            *assumptions,
        ),
    )


class _ReviewProvenance(ModeAProvenance):
    """Record the exact numerator and the review decision."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.retraining_review_trigger import (
            evaluate_retraining_review,
        )

        provenance = super().build(experiment, request)
        review = evaluate_retraining_review(request.parameters)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Numerator is {review.numerator}.",
                    f"Urgency is {review.urgency}.",
                    f"Threshold met is {review.threshold_met}.",
                    f"Decision is {review.decision}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _snapshot_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _SnapshotProvenance(
        evidence_scope="dataset_snapshot_validation",
        limitations=(
            "synthetic dataset snapshot validation",
            "C13-M03 is page 310.",
            "C13-A07 and Code 13.2.py are pages 310-311.",
            "The fixed fixtures and the concrete check rules are supplementary.",
            "distribution_shift is a synthetic coverage proxy.",
            *assumptions,
        ),
    )


class _SnapshotProvenance(ModeAProvenance):
    """Record the selected fixture and its sanitized gate statuses."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.dataset_snapshot_validation import (
            evaluate_dataset_snapshot,
            snapshot_evidence,
        )

        provenance = super().build(experiment, request)
        snapshot = evaluate_dataset_snapshot(request.parameters["fixture"])
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Fixture is {snapshot.fixture}.",
                    f"Snapshot passed is {snapshot.snapshot_passed}.",
                    f"Record count is {snapshot.record_count}.",
                    f"Pass count is {snapshot.pass_count}.",
                    f"Fail count is {snapshot.fail_count}.",
                    f"Not-run count is {snapshot.not_run_count}.",
                    f"Gate evidence is {snapshot_evidence(snapshot.statuses)}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _manifest_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ManifestProvenance(
        evidence_scope="release_manifest_fingerprint",
        limitations=(
            "synthetic release manifest fingerprint",
            "C13-M01 is page 305.",
            "Canonical JSON encoding and synthetic digest inputs are supplementary.",
            "The payload sorts keys, uses compact separators, and omits a trailing newline.",
            *assumptions,
        ),
    )


class _ManifestProvenance(ModeAProvenance):
    """Record the six synthetic digests and the frozen request digest."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        from utm_lab.estimates.release_manifest_fingerprint import (
            evaluate_release_manifest,
        )

        provenance = super().build(experiment, request)
        parameters = request.parameters
        measured = evaluate_release_manifest(parameters)
        byte_count, fingerprint = measured[1], measured[2]
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Schema version is 1.",
                    f"Payload is {byte_count} bytes.",
                    f"Fingerprint is {fingerprint}.",
                    f"Weights digest is {parameters['weights']}.",
                    f"Tokenizer digest is {parameters['tokenizer']}.",
                    f"Dataset lineage digest is {parameters['dataset_lineage']}.",
                    f"Configuration digest is {parameters['configuration']}.",
                    f"Evaluation report digest is {parameters['evaluation_report']}.",
                    f"Serving specification digest is {parameters['serving_specification']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _gateway_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _GatewayProvenance(
        evidence_scope="gateway_route_admission",
        limitations=(
            "synthetic gateway route admission",
            "C12-A04 and Chapter 12 section 3 are pages 286-288.",
            "C12-A12 and Code 12.2.py are page 296.",
            "The fixed endpoint registry, simulated caller scope, smaller bounds, and least-load selection are supplementary.",
            "The caller scope stays separate from the tenant claimed by the request.",
            "Identifiers use the ASCII alphabet A-Za-z0-9._- after trimming.",
            *assumptions,
        ),
    )


class _GatewayProvenance(ModeAProvenance):
    """Record the trimmed envelope and the frozen request digest."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        context = "absent" if parameters.get("context_blob") is None else "present"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Caller scope is {parameters['caller_scope']}.",
                    f"Claimed tenant is {parameters['tenant_id']}.",
                    f"Route is {parameters['route_name']}.",
                    f"Model version is {parameters['model_version']}.",
                    f"Context is {context}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _breaker_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _BreakerProvenance(
        evidence_scope="circuit_breaker_simulation",
        limitations=(
            "deterministic circuit breaker simulation",
            "C12-A08 and Chapter 12 section 5 are pages 290-292.",
            "The consecutive-failure threshold, logical cooldown, and single-probe behavior are supplementary.",
            "One fixed in-memory read-only mock supplies each dispatched outcome.",
            "The circuit starts closed. Fail-fast requests do not dispatch. A probe is admitted once.",
            *assumptions,
        ),
    )


class _BreakerProvenance(ModeAProvenance):
    """Record the script bounds and the frozen request digest."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        count = len(parameters["request_ticks"])
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Failure threshold is {parameters['failure_threshold']}.",
                    f"Cooldown is {parameters['cooldown_ticks']} ticks.",
                    f"Request count is {count}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _worker_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _WorkerProvenance(
        evidence_scope="worker_capacity_sizing",
        limitations=(
            "synthetic additive worker capacity",
            "C12-M03 is page 291.",
            "The exercise is pages 298-299.",
            "The basis-point target and the exact minimum-worker calculations are supplementary.",
            "Requests per second are synthetic. Workers are homogeneous and capacity is additive.",
            "Stability is strict: arrival must be below capacity. Utilization may be 1 or greater.",
            *assumptions,
        ),
    )


class _WorkerProvenance(ModeAProvenance):
    """Record the synthetic rates and the frozen request digest."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Arrival rate is {parameters['arrival_rate']} requests per second.",
                    f"Service rate is {parameters['service_rate_per_worker']} requests per second.",
                    f"Worker count is {parameters['worker_count']}.",
                    f"Target utilization is {parameters['target_utilization_bps']} basis points.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _cache_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _CacheProvenance(
        evidence_scope="cache_latency_budget",
        limitations=(
            "analytical mean latency estimate",
            "C12-M02 is page 291.",
            "The solved exercise is page 299.",
            "Basis-point resolution, exact target comparisons, and integer feasible intervals are supplementary.",
            "Hit and miss durations are complete synthetic path estimates in milliseconds.",
            "Equality at the target is feasible. An empty intersection has no interval bounds.",
            *assumptions,
        ),
    )


class _CacheProvenance(ModeAProvenance):
    """Record the synthetic path inputs and the frozen request digest."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Hit path is {parameters['hit_ms']} ms.",
                    f"Miss path is {parameters['miss_ms']} ms.",
                    f"Hit rate is {parameters['hit_bps']} basis points.",
                    f"Target is {parameters['target_ms']} ms.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _latency_budget_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _LatencyBudgetProvenance(
        evidence_scope="latency_budget_critical_path",
        limitations=(
            "synthetic serial and critical-path latency budget",
            "C12-M01, Chapter 12 section 1, is page 281.",
            "The DAG recurrence and the deterministic tie policy are supplementary.",
            "Durations and delays are caller-supplied synthetic estimates in milliseconds.",
            "Parallel capacity is unlimited. Queue and retry are added once, outside the stage recurrence.",
            "Predecessor ties and equal terminal finishes use the earliest stage declaration.",
            *assumptions,
        ),
    )


class _LatencyBudgetProvenance(ModeAProvenance):
    """Record the synthetic delays and the frozen request digest."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Stage count is {len(parameters['stage_ids'])}.",
                    f"Edge count is {len(parameters['edges'])}.",
                    f"Queue delay is {parameters['queue_ms']} ms.",
                    f"Retry delay is {parameters['retry_ms']} ms.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _scoped_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ScopedProvenance(
        evidence_scope="scoped_memory_read",
        limitations=(
            "scoped synthetic memory read",
            "C11-A10 and C11-A11, Chapter 11 section 5, are pages 265-268.",
            "Figure 11.4 is page 268.",
            "The fixed fixture, exact scope matching, and the expiry boundary are supplementary.",
            "Fixture identity is scoped-memory-fixture-v1.",
            "A record is eligible only when scope matches, status is verified, and expiry is absent or the tick is strictly earlier.",
            *assumptions,
        ),
    )


class _ScopedProvenance(ModeAProvenance):
    """Record the public selector and tick without fixture contents."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Scope selector is {parameters['scope']}.",
                    f"Tick is {parameters['as_of']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _prefix_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _PrefixProvenance(
        evidence_scope="prefix_context_packing",
        limitations=(
            "budgeted prefix context packing",
            "C11-A13 and Code 11.3.py are page 272.",
            "Caller-supplied additive costs and structured accounting are supplementary.",
            "Evidence stays in caller order. The first overflow omits that item and the suffix.",
            "Reported counts are synthetic input costs, not tokenizer measurements.",
            *assumptions,
        ),
    )


class _PrefixProvenance(ModeAProvenance):
    """Record the supplied budget, stopping rule, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Total budget is {parameters['total_budget']}.",
                    f"Generation reserve is {parameters['generation_reserve']}.",
                    f"Mandatory prompt cost is {parameters['mandatory_prompt_cost']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _fusion_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _FusionProvenance(
        evidence_scope="reciprocal_rank_fusion",
        limitations=(
            "reciprocal rank fusion",
            "C11-M03 is page 260.",
            "C11-A07 and Code 11.2.py are page 262.",
            "Strict bounds, exact rational accumulation, and contribution evidence are supplementary.",
            "List ranks are one-based. List indices are zero-based. Fused ranks are one-based.",
            "Ordering uses exact fractions, then ascending canonical ID. Float scores come afterward.",
            *assumptions,
        ),
    )


class _FusionProvenance(ModeAProvenance):
    """Record the damping constant, tie rule, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Damping constant is {request.parameters['k']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _cosine_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _CosineProvenance(
        evidence_scope="cosine_top_k_ranking",
        limitations=(
            "exhaustive cosine top-k ranking",
            "C11-M01 is page 255.",
            "C11-M02, Chapter 11 section 2, is pages 254-258.",
            "Bounded synthetic vectors, the deterministic tie rule, and the top-k contract are supplementary.",
            "Cosine divides the exact integer dot by the product of binary64 square roots.",
            "Equal computed scores keep declaration order. No display rounding is applied.",
            *assumptions,
        ),
    )


class _CosineProvenance(ModeAProvenance):
    """Record the cosine convention, tie rule, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        query = ",".join(str(component) for component in parameters["query"])
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Query is {query}.",
                    f"k is {parameters['k']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _window_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _WindowProvenance(
        evidence_scope="overlapping_token_windows",
        limitations=(
            "overlapping token windows",
            "C11-A03 and C11-A05, Chapter 11 section 2, are pages 254-258.",
            "Code 11.1.py is pages 257-258.",
            "Fixed token windows and returned source offsets are a supplementary adaptation.",
            "The stride is w minus o. Spans are half-open. The final window stops at L.",
            *assumptions,
        ),
    )


class _WindowProvenance(ModeAProvenance):
    """Record the supplied tokens, stride, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        tokens = ",".join(str(token) for token in parameters["token_ids"]) or "none"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Source is {parameters['source_id']}.",
                    f"Width is {parameters['w']} and overlap is {parameters['o']}.",
                    f"Tokens are {tokens}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _redacted_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _RedactedProvenance(
        evidence_scope="redacted_tool_step_trace",
        limitations=(
            "redacted tool step trace",
            "C10-A14 and Code 10.6.py are page 244.",
            "The deterministic clock, failure trace, and result validation are supplementary.",
            "Elapsed time is end_ms minus start_ms. No wall clock is read.",
            "Tool is ledger_lookup. Argument names are account_ref and token.",
            "Every argument value is redacted.",
            *assumptions,
        ),
    )


class _RedactedProvenance(ModeAProvenance):
    """Record the synthetic clock, redaction rule, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Scenario is {parameters['scenario']}.",
                    f"Start is {parameters['start_ms']} and end is {parameters['end_ms']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _recovery_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _RecoveryProvenance(
        evidence_scope="bounded_timeout_recovery",
        limitations=(
            "bounded timeout recovery",
            "C10-A03 is page 233. C10-A07 and Code 10.2.json are page 236.",
            "The solved timeout recovery exercise is page 246.",
            "Retry limits, cache matching rules, and fixture inputs are supplementary.",
            "Only a timeout may retry. Cache fallback requires an exact key, source, and age.",
            "Direct success score is 0.6. Cached score is 0.7.",
            *assumptions,
        ),
    )


class _RecoveryProvenance(ModeAProvenance):
    """Record the script, retry policy, cache rule, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        script = ",".join(parameters["response_script"])
        permission = "true" if parameters["allow_cache_reuse"] else "false"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Script is {script}.",
                    f"Attempts are {parameters['max_attempts']} and budget is {parameters['call_budget']}.",
                    f"Request key is {parameters['request_key']}.",
                    f"Expected source is {parameters['expected_source']}.",
                    f"Cache reuse is {permission}.",
                    f"Allowed cache age is {parameters['allowed_cache_age']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _chain_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ChainProvenance(
        evidence_scope="verified_tool_chain",
        limitations=(
            "verified tool chain",
            "C10-A04 and Figure 10.2 are page 234. C10-A09 and Code 10.4.py are page 238.",
            "The mock permission gate, fixture selectors, and structured trace are supplementary.",
            "Risk notification requires score > 0.8 and allow_mock_notification.",
            "The verified account id is passed unchanged. Notification priority is high.",
            *assumptions,
        ),
    )


class _ChainProvenance(ModeAProvenance):
    """Record the fixtures, threshold, permission, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        permission = "true" if parameters["allow_mock_notification"] else "false"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Customer id is {parameters['customer_id']}.",
                    f"Lookup fixture is {parameters['lookup_fixture']}.",
                    f"Risk fixture is {parameters['risk_fixture']}.",
                    f"Permission is {permission}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _dispatch_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _DispatchProvenance(
        evidence_scope="typed_tool_dispatch",
        limitations=(
            "typed tool dispatch",
            "C10-M01 is page 229. C10-M02 and C10-A02 are pages 230-233.",
            "Code 10.1.py is page 232. Code 10.8.pseudo is page 246.",
            "Strict argument validation and diagnostic outcome codes are supplementary.",
            "The host permits add_numbers and denies send_email. Proposals cannot change that policy.",
            "Order is resolve, validate, authorize, bind, then one dispatch.",
            *assumptions,
        ),
    )


class _DispatchProvenance(ModeAProvenance):
    """Record the fixed registry, host policy, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        keys = ", ".join(parameters["argument_keys"]) or "none"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Tool is {parameters['tool_name']}.",
                    f"Argument keys are {keys}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _repair_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _RepairProvenance(
        evidence_scope="bounded_proposal_repair",
        limitations=(
            "bounded proposal repair",
            "C09-M07, Chapter 9 section 5, is page 222. C09-A03 is pages 215-218.",
            (
                "Scripted proposals, fixed repair-budget charges, and termination "
                "precedence are supplementary policies."
            ),
            "Verification reuses the exact half-up discount check.",
            "The initial proposal costs nothing. Each consumed revision costs one budget unit.",
            "After a mismatch the guards are revision_limit, then budget_exhausted, then script_exhausted.",
            *assumptions,
        ),
    )


class _RepairProvenance(ModeAProvenance):
    """Record the script, repair-cost convention, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        revisions = ", ".join(str(item) for item in parameters["revisions"]) or "empty"
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Initial proposal is {parameters['initial_proposed_cents']}.",
                    f"Revisions are {revisions}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _masked_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _MaskedProvenance(
        evidence_scope="masked_categorical_distribution",
        limitations=(
            "masked categorical distribution",
            "C09-M04, Chapter 9 section 3, is page 218. The solved exercise is page 223.",
            "Figure 9.5 on page 219 is illustrative context.",
            "The mask is caller-supplied. Normalization uses admitted positions only.",
            "Forbidden probabilities are exactly zero. Arithmetic is IEEE-754 binary64.",
            "Approximate comparisons use relative and absolute tolerance 1e-12.",
            *assumptions,
        ),
    )


class _MaskedProvenance(ModeAProvenance):
    """Record the caller-supplied mask, precision, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        mask = ", ".join("true" if item else "false" for item in parameters["mask"])
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Mask is {mask}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _gated_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _GatedProvenance(
        evidence_scope="dependency_gated_tasks",
        limitations=(
            "dependency-gated task simulation",
            "C09-A07, Chapter 9 section 4, is pages 220-221.",
            "Among ready tasks, the earliest declared task is visited next.",
            "A task is dispatched once only when every direct parent is verified.",
            "A true mock outcome verifies the task. A false mock outcome fails it.",
            "A failed or blocked parent blocks the child without using its scripted outcome.",
            *assumptions,
        ),
    )


class _GatedProvenance(ModeAProvenance):
    """Record the visit rule, mock policy, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        task_ids = ", ".join(str(item) for item in parameters["task_ids"])
        outcomes = ", ".join("true" if item else "false" for item in parameters["outcomes"])
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Task ids are {task_ids}.",
                    f"Scripted outcomes are {outcomes}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _discount_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _DiscountProvenance(
        evidence_scope="discount_proposal_verification",
        limitations=(
            "discount calculation and proposal verification",
            "C09-A03 is pages 215-218. Code 9.1.py is page 216.",
            "Integer cents, basis points, and final-price half-up rounding are supplementary policies.",
            "expected_final_cents = (base_cents * (10000-discount_bps) + 5000) // 10000.",
            "Half-up rounding is applied once to the final price.",
            "signed_difference preserves the proposal minus the expected final amount.",
            *assumptions,
        ),
    )


class _DiscountProvenance(ModeAProvenance):
    """Record the cent convention, rounding policy, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    (
                        f"Base is {parameters['base_cents']} cents. "
                        f"Discount is {parameters['discount_bps']} basis points. "
                        f"Proposed final is {parameters['proposed_final_cents']} cents."
                    ),
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _planner_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _PlannerProvenance(
        evidence_scope="working_context_budget_planner",
        limitations=(
            "bounded working-context budget planner",
            "C08-W03 is pages 198-199. C08-A05 and Figure 8.5 are page 198 and are illustrative context.",
            "The greedy selection policy is supplementary.",
            "Token costs are caller-supplied.",
            "Reservation requires G + H <= C. item_budget = C - G - H.",
            "Optional items use descending priority, then earliest original input position.",
            "Selected and omitted optional ids stay in original input order.",
            *assumptions,
        ),
    )


class _PlannerProvenance(ModeAProvenance):
    """Record the reservation, greedy rule, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        required = ", ".join(str(item) for item in parameters["required"])
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    (
                        f"Capacity is {parameters['capacity']}, generation reserve is "
                        f"{parameters['generation_reserve']}, and overhead is {parameters['overhead']}."
                    ),
                    f"Required ids are {required}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _bounded_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _BoundedProvenance(
        evidence_scope="bounded_retry_diagnostic",
        limitations=(
            "bounded in-memory retry diagnostic",
            "Chapter 8 section 2 is pages 191-195. C08-W01 and C08-A02 use that range. C08-M02 is pages 194-195.",
            "The retry rules are supplemental extensions.",
            "Each dispatch costs one budget unit. Verified evidence is 7.",
            "Guards before dispatch are step_limit, then budget_exhausted, then script_exhausted.",
            "Verified ok, permanent_error, and retry_limit stop before the next guards.",
            *assumptions,
        ),
    )


class _BoundedProvenance(ModeAProvenance):
    """Record the script, retry policy, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        outcomes = ", ".join(str(item) for item in parameters["outcomes"])
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Scripted outcomes are {outcomes}.",
                    f"Step cap is {parameters['max_steps']}.",
                    f"Budget is {parameters['budget']} and max retries is {parameters['max_retries']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _mock_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _MockProvenance(
        evidence_scope="bounded_mock_agent_loop",
        limitations=(
            "bounded in-memory mock agent loop",
            "C08-W01 is pages 191-195. C08-M02 is pages 194-195. Code 8.3.py is pages 202-203.",
            "Typed scenario controls, host admission, the step cap, and independent goal verification are supplemental extensions.",
            "Each dispatched tool costs one budget unit. The host checks membership, typed arguments, permission, and affordability.",
            "Guards before a proposal are step_limit, then budget_exhausted. goal_verified stops before the next guards.",
            *assumptions,
        ),
    )


class _MockProvenance(ModeAProvenance):
    """Record the scenario, fixed costs, and frozen request."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        parameters = request.parameters
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    f"Scenario is {parameters['scenario']}.",
                    f"Addition is allowed: {parameters['allow_add']}.",
                    f"Step cap is {parameters['max_steps']} and budget is {parameters['budget']}.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _distillation_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _DistillationProvenance(
        evidence_scope="analytical_temperature_scaled_distillation",
        limitations=(
            "temperature-scaled forward KL distillation loss",
            _DISTILLATION_FORMULA,
            "C06-M02 and C06-W01 supply the distillation references.",
            "KL is forward KL(teacher||student). CE uses temperature 1.",
            "Vocabulary order is exact. A true mask entry is active.",
            "Losses are natural logarithms, in nats. Arithmetic is IEEE-754 binary64.",
            *assumptions,
        ),
    )


class _DistillationProvenance(ModeAProvenance):
    """Record forward KL, vocabulary alignment, and the active-row reduction."""

    def build(self, experiment: ExperimentDescriptor, request: ResolvedRequest) -> Provenance:
        provenance = super().build(experiment, request)
        return provenance.model_copy(
            update={
                "limitations": (
                    *provenance.limitations,
                    "Targets are vocabulary IDs. Teacher and student vocabularies stay in order.",
                    "Ignored positions are excluded from both reductions.",
                    "Resolved inputs are frozen by the request digest.",
                )
            }
        )


def _layer_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _LayerProvenance(
        evidence_scope="analytical_layer_reconstruction_error",
        limitations=(
            "analytical layer reconstruction error comparison",
            _LAYER_FORMULA,
            "C05-M04 and Figure 5.4 supply the layer-local reconstruction references.",
            "The trace identity is derived.",
            *assumptions,
        ),
    )


def _grouped_storage_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _GroupedStorageProvenance(
        evidence_scope="analytical_grouped_quantization_storage",
        limitations=(
            "analytical grouped quantization storage estimate",
            _STORAGE_FORMULA,
            "C05-M02 and C05-M03 supply the public references. Both layouts are derived.",
            *assumptions,
        ),
    )


def _symmetric_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _SymmetricProvenance(
        evidence_scope="deterministic_symmetric_granularity",
        limitations=(
            "deterministic symmetric granularity comparison",
            _SYMMETRIC_FORMULA,
            "C05-M02 supplies the section reference. Figure 5.3 is qualitative context.",
            *assumptions,
        ),
    )


def _affine_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _AffineProvenance(
        evidence_scope="deterministic_scalar_affine_quantization",
        limitations=(
            "deterministic scalar affine quantization diagnostic",
            _AFFINE_FORMULA,
            "C05-M01 and Figure 5.2 supply the public quantization references.",
            *assumptions,
        ),
    )


def _dpo_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _DpoProvenance(
        evidence_scope="deterministic_dpo_loss",
        limitations=(
            "deterministic single-pair DPO loss diagnostic",
            _DPO_FORMULA,
            "C04-M07 and correction PC-108 supply the public loss references.",
            *assumptions,
        ),
    )


def _packed_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _PackedProvenance(
        evidence_scope="deterministic_packed_causal_sequences",
        limitations=(
            "deterministic packed causal sequences",
            _PACKED_FORMULA,
            "C04-W05 and Code 4.6.py supply the public packing references.",
            *assumptions,
        ),
    )


def _schedule_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ScheduleProvenance(
        evidence_scope="deterministic_learning_rate_schedule",
        limitations=(
            "deterministic linear warmup and cosine learning-rate diagnostic",
            _SCHEDULE_FORMULA,
            "C04-M05 supplies the public schedule reference.",
            *assumptions,
        ),
    )


def _arithmetic_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _ArithmeticProvenance(
        evidence_scope="deterministic_synthetic_arithmetic_verification",
        limitations=(
            "deterministic synthetic arithmetic proposal verification",
            _ARITHMETIC_FORMULA,
            "The row ledger and ordered-seed deduplication are supplementary.",
            *assumptions,
        ),
    )


def _mixture_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _MixtureProvenance(
        evidence_scope="deterministic_source_mixture_budget",
        limitations=(
            "deterministic source-mixture probabilities and integer budget plan",
            _MIXTURE_FORMULA,
            "Counts are planned allocations. The plan does not draw tokens.",
            *assumptions,
        ),
    )


def _minhash_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _MinhashProvenance(
        evidence_scope="deterministic_minhash_lsh_comparison",
        limitations=(
            "deterministic exact shingle Jaccard, MinHash, and LSH comparison",
            _MINHASH_FORMULA,
            "Empty and whitespace-only documents are an explicit adaptation of the listing.",
            *assumptions,
        ),
    )


def _utf8_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _Utf8Provenance(
        evidence_scope="deterministic_utf8_byte_tokenizer",
        limitations=(
            "deterministic UTF-8 byte tokenizer diagnostic",
            _UTF8_FORMULA,
            "The corpus-weighted ratio and strict round-trip check are supplementary.",
            *assumptions,
        ),
    )


def _induction_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _InductionProvenance(
        evidence_scope="deterministic_induction_pattern_completion",
        limitations=(
            "deterministic induction pattern completion",
            _INDUCTION_FORMULA,
            "The sequence and both selection rules are a supplementary symbolic baseline.",
            "Figure 3.7 is qualitative context.",
            *assumptions,
        ),
    )


def _checkpoint_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _CheckpointProvenance(
        evidence_scope="deterministic_checkpoint_scoring_comparison",
        limitations=(
            "deterministic checkpoint scoring comparison",
            _CHECKPOINT_FORMULA,
            "The synthetic data and both scoring rules are a supplementary illustration of measurement dependence.",
            "Figure 3.6 is qualitative context.",
            *assumptions,
        ),
    )


def _feature_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _FeatureProvenance(
        evidence_scope="deterministic_feature_superposition",
        limitations=(
            "deterministic tied-readout feature superposition",
            _FEATURE_FORMULA,
            *assumptions,
        ),
    )


def _nll_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _NllProvenance(
        evidence_scope="deterministic_causal_nll_entropy",
        limitations=(
            "deterministic causal next-token NLL and predictive entropy",
            _NLL_FORMULA,
            *assumptions,
        ),
    )


def _kv_parity_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _KvParityProvenance(
        evidence_scope="deterministic_kv_cache_attention_parity",
        limitations=(
            "deterministic full-sequence and run-local KV-cache attention",
            _KV_PARITY_FORMULA,
            "Arithmetic is IEEE-754 binary64 with relative tolerance 1e-12 and absolute tolerance 1e-12.",
            "Projection counts are execution evidence, not a speed or memory claim.",
            *assumptions,
        ),
    )


def _cell_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _CellProvenance(
        evidence_scope="deterministic_pre_norm_transformer_cell",
        limitations=(
            "deterministic pre-norm transformer cell",
            _CELL_FORMULA,
            "Stage order is LayerNorm, causal attention, residual, LayerNorm, ReLU FFN, residual.",
            "Arithmetic is IEEE-754 binary64 with relative tolerance 1e-12 and absolute tolerance 1e-12.",
            *assumptions,
        ),
    )


def _ffn_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return ModeAProvenance(
        evidence_scope="deterministic_position_wise_relu_ffn",
        limitations=(
            "deterministic position-wise ReLU feed-forward reference calculation",
            _FFN_FORMULA,
            *assumptions,
        ),
    )


def _normalization_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return _NormalizationProvenance(
        evidence_scope="deterministic_token_row_normalization",
        limitations=(
            "deterministic token-row LayerNorm and RMSNorm reference calculation",
            _NORMALIZATION_FORMULA,
            *assumptions,
        ),
    )


def _rope_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return ModeAProvenance(
        evidence_scope="deterministic_rope_relative_position",
        limitations=(
            "deterministic RoPE geometry and unscaled relative-position scores",
            _ROPE_FORMULA,
            *assumptions,
        ),
    )


def _multi_head_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return ModeAProvenance(
        evidence_scope="deterministic_multi_head_causal_self_attention",
        limitations=(
            "deterministic multi-head causal self-attention reference calculation",
            _MULTI_HEAD_FORMULA,
            *assumptions,
        ),
    )


def _attention_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return ModeAProvenance(
        evidence_scope="deterministic_single_head_causal_self_attention",
        limitations=(
            "deterministic single-head causal self-attention reference calculation",
            _ATTENTION_FORMULA,
            *assumptions,
        ),
    )


def _gqa_provenance(assumptions: tuple[str, ...]) -> ModeAProvenance:
    return ModeAProvenance(
        evidence_scope="analytical_gqa_swa_comparison",
        limitations=(
            "analytical GQA and sliding-window payload comparison",
            _GQA_FORMULA,
            *assumptions,
        ),
    )
