"""Normative V15 unit identity. Titles and page ranges are fixed for B02."""

from typing import NamedTuple


class NormativeUnit(NamedTuple):
    display_order: int
    unit_id: str
    title: str
    page_start: int
    page_end: int
    experiment_ids: tuple[str, ...]


NORMATIVE_UNITS: tuple[NormativeUnit, ...] = (
    NormativeUnit(
        1,
        "Chapter_01",
        "Compact Models in the Post-Scaling Era",
        1,
        16,
        (
            "ch01.kv_cache_estimator",
            "ch01.weight_memory_budget",
            "ch01.fixed_compute_allocation",
            "ch01.sequential_episode_latency",
            "ch01.expected_cascade_cost",
            "ch01.gqa_swa_comparison",
        ),
    ),
    NormativeUnit(
        2,
        "Chapter_02",
        "Anatomy of Transformer Models",
        17,
        62,
        (
            "ch02.single_head_causal_self_attention",
            "ch02.multi_head_causal_self_attention",
            "ch02.rope_relative_position",
            "ch02.token_row_normalization",
            "ch02.position_wise_relu_ffn",
            "ch02.pre_norm_transformer_cell",
            "ch02.kv_cache_attention_parity",
        ),
    ),
    NormativeUnit(
        3,
        "Chapter_03",
        "The Science of Emergent Intelligence",
        63,
        85,
        (
            "ch03.causal_nll_entropy",
            "ch03.feature_superposition",
            "ch03.checkpoint_scoring_comparison",
            "ch03.induction_pattern_completion",
        ),
    ),
    NormativeUnit(
        4,
        "Chapter_04",
        "Efficient Model Training",
        86,
        115,
        (
            "ch04.utf8_byte_tokenizer_diagnostic",
            "ch04.minhash_lsh_comparison",
            "ch04.source_mixture_budget",
            "ch04.synthetic_arithmetic_verification",
            "ch04.learning_rate_schedule",
            "ch04.packed_causal_sequences",
            "ch04.dpo_loss_diagnostic",
        ),
    ),
    NormativeUnit(
        5,
        "Chapter_05",
        "Quantization Techniques",
        116,
        135,
        (
            "ch05.scalar_affine_quantization",
            "ch05.symmetric_granularity_comparison",
            "ch05.grouped_quantization_storage",
            "ch05.layer_reconstruction_error",
            "ch05.supplied_latency_summary",
        ),
    ),
    NormativeUnit(
        6,
        "Chapter_06",
        "Knowledge Distillation for SLMs",
        136,
        163,
        (
            "ch06.temperature_scaled_distillation",
            "ch06.topk_bucketed_kl",
            "ch06.projected_hidden_state_matching",
        ),
    ),
    NormativeUnit(
        7,
        "Chapter_07",
        "Parameter-Efficient Fine-Tuning",
        164,
        186,
        (
            "ch07.lora_forward_merge_equivalence",
            "ch07.weighted_lora_composition",
            "ch07.capability_retention_gates",
        ),
    ),
    NormativeUnit(
        8,
        "Chapter_08",
        "Foundations of Agentic AI",
        187,
        210,
        (
            "ch08.mock_agent_loop",
            "ch08.bounded_retry_diagnostic",
            "ch08.working_context_budget_planner",
        ),
    ),
    NormativeUnit(
        9,
        "Chapter_09",
        "Reasoning Enhancement for Small Models",
        211,
        227,
        (
            "ch09.discount_proposal_verification",
            "ch09.dependency_gated_tasks",
            "ch09.masked_categorical_distribution",
            "ch09.bounded_proposal_repair",
        ),
    ),
    NormativeUnit(
        10,
        "Chapter_10",
        "Tool Use and External Function Integration",
        228,
        250,
        (
            "ch10.typed_tool_dispatch",
            "ch10.verified_tool_chain",
            "ch10.bounded_timeout_recovery",
            "ch10.redacted_tool_step_trace",
        ),
    ),
    NormativeUnit(
        11,
        "Chapter_11",
        "Memory Construction: RAG and Beyond",
        251,
        279,
        (
            "ch11.overlapping_token_windows",
            "ch11.cosine_top_k_ranking",
            "ch11.reciprocal_rank_fusion",
            "ch11.prefix_context_packing",
            "ch11.scoped_memory_read",
        ),
    ),
    NormativeUnit(
        12,
        "Chapter_12",
        "Software Architecture for SLM-Based Systems",
        280,
        302,
        (
            "ch12.latency_budget_critical_path",
            "ch12.cache_latency_budget",
            "ch12.worker_capacity_sizing",
            "ch12.circuit_breaker_simulation",
            "ch12.gateway_route_admission",
        ),
    ),
    NormativeUnit(
        13,
        "Chapter_13",
        "MLOps for Small Models",
        303,
        325,
        (
            "ch13.release_manifest_fingerprint",
            "ch13.registry_lineage",
            "ch13.dataset_snapshot_validation",
            "ch13.retraining_review_trigger",
            "ch13.release_acceptance_gate",
            "ch13.canary_promotion_simulation",
            "ch13.feedback_coverage_drift",
        ),
    ),
    NormativeUnit(
        14,
        "Chapter_14",
        "Deployment Patterns",
        326,
        348,
        (
            "ch14.synthetic_stream_metrics",
            "ch14.windowed_token_throughput",
            "ch14.memory_domain_capacity",
            "ch14.continuous_batching_simulation",
        ),
    ),
    NormativeUnit(
        15,
        "Chapter_15",
        "Security and Ethical Considerations",
        349,
        371,
        (
            "ch15.ticket_action_review_gate",
            "ch15.expected_additive_risk",
            "ch15.schema_violation_rate",
            "ch15.slice_error_rate_comparison",
            "ch15.context_authority_gate",
        ),
    ),
    NormativeUnit(
        16,
        "Chapter_16",
        "End-to-End Agentic Systems",
        372,
        396,
        (
            "ch16.independent_stage_reliability",
            "ch16.constrained_policy_selection",
            "ch16.bounded_workflow_simulation",
            "ch16.staged_etl_simulation",
            "ch16.gated_e2e_composite_score",
        ),
    ),
    NormativeUnit(
        17,
        "Chapter_17",
        "Evaluating Agentic SLMs",
        397,
        418,
        (
            "ch17.plan_adherence",
            "ch17.retrieval_ranking_metrics",
            "ch17.repeated_run_consistency",
            "ch17.weighted_episode_success",
            "ch17.latency_penalized_episode_score",
        ),
    ),
    NormativeUnit(
        18,
        "Chapter_18",
        "Future Directions in Agentic SLMs",
        419,
        442,
        (
            "ch18.utility_per_joule",
            "ch18.constrained_route_selection",
            "ch18.bounded_proposal_validation",
            "ch18.team_latency_proxy",
            "ch18.hardware_cost_tradeoff",
        ),
    ),
    NormativeUnit(
        19,
        "Appendix_A",
        "Mathematical Language and Core Notation",
        443,
        468,
        (
            "appa.finite_mapping_properties",
            "appa.finite_set_operations",
            "appa.vector_distance_and_angle",
            "appa.planar_rotation_equivalence",
            "appa.finite_indexed_aggregation",
        ),
    ),
    NormativeUnit(
        20,
        "Appendix_B",
        "Linear Algebra and Matrix Products for Transformer Models",
        469,
        499,
        (
            "appb.rectangular_matrix_product",
            "appb.linear_map_basis_and_probes",
            "appb.linear_map_image_and_kernel",
            "appb.vector_projection_and_residual",
            "appb.qkv_projection_shape_ledger",
        ),
    ),
    NormativeUnit(
        21,
        "Appendix_C",
        "Probability, Distributions, and Statistical Notation",
        500,
        520,
        (
            "appc.categorical_distribution_and_event_mass",
            "appc.joint_marginal_and_conditional_mass",
            "appc.population_and_weighted_moments",
            "appc.categorical_information_measures",
            "appc.temperature_softmax_and_greedy",
            "appc.autoregressive_sequence_factorization",
        ),
    ),
)

UNITS_BY_ID: dict[str, NormativeUnit] = {unit.unit_id: unit for unit in NORMATIVE_UNITS}

CHAPTER1_PARAMETER_KEYS: tuple[str, ...] = (
    "layers",
    "kv_heads",
    "head_dim",
    "batch",
    "cached_tokens",
    "bytes_per_element",
)

CHAPTER1_EXPERIMENT_ID = "ch01.kv_cache_estimator"
WEIGHT_EXPERIMENT_ID = "ch01.weight_memory_budget"
FIXED_COMPUTE_EXPERIMENT_ID = "ch01.fixed_compute_allocation"
CACHE_EXPERIMENT_ID = "ch12.cache_latency_budget"
CACHE_PARAMETER_KEYS: tuple[str, ...] = (
    "hit_ms",
    "miss_ms",
    "hit_bps",
    "target_ms",
)
CIRCUIT_BREAKER_EXPERIMENT_ID = "ch12.circuit_breaker_simulation"
CIRCUIT_BREAKER_PARAMETER_KEYS: tuple[str, ...] = (
    "failure_threshold",
    "cooldown_ticks",
    "request_ticks",
    "request_outcomes",
)
GATEWAY_EXPERIMENT_ID = "ch12.gateway_route_admission"
MANIFEST_EXPERIMENT_ID = "ch13.release_manifest_fingerprint"
LINEAGE_EXPERIMENT_ID = "ch13.registry_lineage"
SNAPSHOT_EXPERIMENT_ID = "ch13.dataset_snapshot_validation"
RETRAIN_EXPERIMENT_ID = "ch13.retraining_review_trigger"
RETRAIN_PARAMETER_KEYS: tuple[str, ...] = (
    "signals_bps",
    "weights_bps",
    "threshold_bps",
    "mandatory_policy_review",
)
RETRIEVAL_EXPERIMENT_ID = "ch17.retrieval_ranking_metrics"
RETRIEVAL_PARAMETER_KEYS: tuple[str, ...] = (
    "k",
    "queries",
    "query_count",
)
CONSISTENCY_EXPERIMENT_ID = "ch17.repeated_run_consistency"
CONSISTENCY_PARAMETER_KEYS: tuple[str, ...] = (
    "task_id",
    "run_ids",
    "pairs",
    "run_count",
    "pair_count",
)
EPISODE_SUCCESS_EXPERIMENT_ID = "ch17.weighted_episode_success"
EPISODE_SUCCESS_PARAMETER_KEYS: tuple[str, ...] = (
    "episodes",
    "episode_count",
)
PENALIZED_EXPERIMENT_ID = "ch17.latency_penalized_episode_score"
PENALIZED_PARAMETER_KEYS: tuple[str, ...] = (
    "final_success",
    "mandatory_constraints_met",
    "quality_bps",
    "weights_bps",
    "total_latency_ms",
    "latency_ref_ms",
    "component_count",
)
UTILITY_EXPERIMENT_ID = "ch18.utility_per_joule"
UTILITY_PARAMETER_KEYS: tuple[str, ...] = (
    "dimensions",
    "average_power_mw",
    "duration_ms",
    "dimension_count",
)
ROUTE_EXPERIMENT_ID = "ch18.constrained_route_selection"
ROUTE_PARAMETER_KEYS: tuple[str, ...] = (
    "max_latency_ms",
    "max_memory_mib",
    "max_peak_power_mw",
    "max_thermal_load_units",
    "require_local",
    "candidates",
    "candidate_count",
)
VALIDATION_EXPERIMENT_ID = "ch18.bounded_proposal_validation"
VALIDATION_PARAMETER_KEYS: tuple[str, ...] = (
    "proposals",
    "min_value",
    "max_value",
    "divisor",
    "max_attempts",
    "proposal_count",
)
PROXY_EXPERIMENT_ID = "ch18.team_latency_proxy"
PROXY_PARAMETER_KEYS: tuple[str, ...] = (
    "agents",
    "communications",
    "agent_count",
    "communication_count",
)
HARDWARE_EXPERIMENT_ID = "ch18.hardware_cost_tradeoff"
HARDWARE_PARAMETER_KEYS: tuple[str, ...] = (
    "weights_bps",
    "designs",
    "design_count",
)
MAPPING_EXPERIMENT_ID = "appa.finite_mapping_properties"
MAPPING_PARAMETER_KEYS: tuple[str, ...] = (
    "domain_ids",
    "codomain_ids",
    "pairs",
    "domain_count",
    "codomain_count",
    "pair_count",
)
SETS_EXPERIMENT_ID = "appa.finite_set_operations"
SETS_PARAMETER_KEYS: tuple[str, ...] = (
    "universe_values",
    "left_values",
    "right_values",
    "universe_count",
    "left_count",
    "right_count",
)
VECTOR_EXPERIMENT_ID = "appa.vector_distance_and_angle"
VECTOR_PARAMETER_KEYS: tuple[str, ...] = ("u", "v", "dimension")
ROTATION_EXPERIMENT_ID = "appa.planar_rotation_equivalence"
ROTATION_PARAMETER_KEYS: tuple[str, ...] = ("vector", "angle_deg", "coordinate_count")
AGGREGATION_EXPERIMENT_ID = "appa.finite_indexed_aggregation"
AGGREGATION_PARAMETER_KEYS: tuple[str, ...] = ("values", "value_count")
PRODUCT_EXPERIMENT_ID = "appb.rectangular_matrix_product"
PRODUCT_PARAMETER_KEYS: tuple[str, ...] = (
    "left",
    "right",
    "left_rows",
    "left_cols",
    "right_rows",
    "right_cols",
)
LINEAR_EXPERIMENT_ID = "appb.linear_map_basis_and_probes"
LINEAR_PARAMETER_KEYS: tuple[str, ...] = (
    "inputs",
    "weights",
    "input_rows",
    "input_cols",
    "weight_rows",
    "weight_cols",
)
IMAGE_EXPERIMENT_ID = "appb.linear_map_image_and_kernel"
IMAGE_PARAMETER_KEYS: tuple[str, ...] = (
    "weights",
    "weight_rows",
    "weight_cols",
)
PROJECTION_EXPERIMENT_ID = "appb.vector_projection_and_residual"
PROJECTION_PARAMETER_KEYS: tuple[str, ...] = ("x", "direction", "dimension")
CATEGORICAL_EXPERIMENT_ID = "appc.categorical_distribution_and_event_mass"
CATEGORICAL_PARAMETER_KEYS: tuple[str, ...] = (
    "vocabulary_ids",
    "masses_bps",
    "target_id",
    "event_ids",
    "vocabulary_count",
)
JOINT_EXPERIMENT_ID = "appc.joint_marginal_and_conditional_mass"
JOINT_PARAMETER_KEYS: tuple[str, ...] = (
    "x_ids",
    "y_ids",
    "joint_masses_bps",
    "x_count",
    "y_count",
)
MOMENTS_EXPERIMENT_ID = "appc.population_and_weighted_moments"
MOMENTS_PARAMETER_KEYS: tuple[str, ...] = (
    "values",
    "masses_bps",
    "observation_count",
)
INFORMATION_EXPERIMENT_ID = "appc.categorical_information_measures"
INFORMATION_PARAMETER_KEYS: tuple[str, ...] = (
    "vocabulary_ids",
    "p_masses_bps",
    "q_masses_bps",
    "target_id",
    "vocabulary_count",
)
SOFTMAX_EXPERIMENT_ID = "appc.temperature_softmax_and_greedy"
SOFTMAX_PARAMETER_KEYS: tuple[str, ...] = (
    "vocabulary_ids",
    "logits",
    "temperature_milli",
    "vocabulary_count",
)
FACTORIZATION_EXPERIMENT_ID = "appc.autoregressive_sequence_factorization"
FACTORIZATION_PARAMETER_KEYS: tuple[str, ...] = (
    "vocabulary_ids",
    "observed_ids",
    "conditional_masses_bps",
    "score_mask",
    "vocabulary_count",
    "position_count",
)
LEDGER_EXPERIMENT_ID = "appb.qkv_projection_shape_ledger"
LEDGER_PARAMETER_KEYS: tuple[str, ...] = (
    "inputs",
    "query_weights",
    "key_weights",
    "value_weights",
    "input_rows",
    "input_cols",
    "query_cols",
    "key_cols",
    "value_cols",
)
SNAPSHOT_PARAMETER_KEYS: tuple[str, ...] = (
    "fixture",
    "selector_length",
)
LINEAGE_PARAMETER_KEYS: tuple[str, ...] = (
    "artifacts",
    "target_id",
    "artifact_count",
)
MANIFEST_PARAMETER_KEYS: tuple[str, ...] = (
    "weights",
    "tokenizer",
    "dataset_lineage",
    "configuration",
    "evaluation_report",
    "serving_specification",
    "component_count",
)
GATEWAY_PARAMETER_KEYS: tuple[str, ...] = (
    "caller_scope",
    "correlation_id",
    "tenant_id",
    "route_name",
    "model_version",
    "input_text",
    "context_blob",
    "input_length",
)
LATENCY_BUDGET_EXPERIMENT_ID = "ch12.latency_budget_critical_path"
LATENCY_BUDGET_PARAMETER_KEYS: tuple[str, ...] = (
    "stage_ids",
    "durations",
    "edges",
    "queue_ms",
    "retry_ms",
)
LATENCY_EXPERIMENT_ID = "ch01.sequential_episode_latency"
CASCADE_EXPERIMENT_ID = "ch01.expected_cascade_cost"
GQA_EXPERIMENT_ID = "ch01.gqa_swa_comparison"
ATTENTION_EXPERIMENT_ID = "ch02.single_head_causal_self_attention"
MULTI_HEAD_EXPERIMENT_ID = "ch02.multi_head_causal_self_attention"
ROPE_EXPERIMENT_ID = "ch02.rope_relative_position"
NORMALIZATION_EXPERIMENT_ID = "ch02.token_row_normalization"
FFN_EXPERIMENT_ID = "ch02.position_wise_relu_ffn"
CELL_EXPERIMENT_ID = "ch02.pre_norm_transformer_cell"
CHAIN_EXPERIMENT_ID = "ch10.verified_tool_chain"
CHAIN_PARAMETER_KEYS: tuple[str, ...] = (
    "customer_id",
    "lookup_fixture",
    "risk_fixture",
    "allow_mock_notification",
)
KV_PARITY_EXPERIMENT_ID = "ch02.kv_cache_attention_parity"
NLL_EXPERIMENT_ID = "ch03.causal_nll_entropy"
ACCEPTANCE_EXPERIMENT_ID = "ch13.release_acceptance_gate"
CANARY_EXPERIMENT_ID = "ch13.canary_promotion_simulation"
CANARY_PARAMETER_KEYS: tuple[str, ...] = (
    "baseline_id",
    "candidate_id",
    "baseline_rollback_ready",
    "evidence",
    "evidence_count",
)
FEEDBACK_EXPERIMENT_ID = "ch13.feedback_coverage_drift"
FEEDBACK_PARAMETER_KEYS: tuple[str, ...] = (
    "baseline",
    "current",
    "count_total",
)
ACCEPTANCE_PARAMETER_KEYS: tuple[str, ...] = (
    "quality_bps",
    "minimum_quality_bps",
    "latency_ms",
    "maximum_latency_ms",
    "memory_mib",
    "maximum_memory_mib",
    "reliability_bps",
    "minimum_reliability_bps",
    "cost_micro",
    "maximum_cost_micro",
    "policy_passed",
)
ADHERENCE_EXPERIMENT_ID = "ch17.plan_adherence"
ADHERENCE_PARAMETER_KEYS: tuple[str, ...] = (
    "required_checkpoint_ids",
    "steps",
    "checkpoint_count",
    "step_count",
)
AFFINE_EXPERIMENT_ID = "ch05.scalar_affine_quantization"
SYMMETRIC_EXPERIMENT_ID = "ch05.symmetric_granularity_comparison"
LATENCY_SUMMARY_EXPERIMENT_ID = "ch05.supplied_latency_summary"
LATENCY_SUMMARY_PARAMETER_KEYS: tuple[str, ...] = (
    "samples",
    "sample_count",
)
LAYER_EXPERIMENT_ID = "ch05.layer_reconstruction_error"
LORA_EXPERIMENT_ID = "ch07.lora_forward_merge_equivalence"
LORA_PARAMETER_KEYS: tuple[str, ...] = (
    "w0",
    "factor_a",
    "factor_b",
    "inputs",
    "alpha",
    "batch_count",
    "d_in",
    "d_out",
    "rank",
    "element_count",
)
WEIGHTED_EXPERIMENT_ID = "ch07.weighted_lora_composition"
WEIGHTED_PARAMETER_KEYS: tuple[str, ...] = (
    "w0",
    "inputs",
    "factor_a1",
    "factor_b1",
    "alpha_1",
    "coefficient_1",
    "factor_a2",
    "factor_b2",
    "alpha_2",
    "coefficient_2",
    "batch_count",
    "d_in",
    "d_out",
    "rank_1",
    "rank_2",
    "combined_width",
    "element_count",
)
FUSION_EXPERIMENT_ID = "ch11.reciprocal_rank_fusion"
FUSION_PARAMETER_KEYS: tuple[str, ...] = (
    "ranked_lists",
    "k",
)
COMPOSITE_EXPERIMENT_ID = "ch16.gated_e2e_composite_score"
COMPOSITE_PARAMETER_KEYS: tuple[str, ...] = (
    "metrics_bps",
    "weights_bps",
    "required_gates",
    "component_count",
)
COSINE_EXPERIMENT_ID = "ch11.cosine_top_k_ranking"
COSINE_PARAMETER_KEYS: tuple[str, ...] = (
    "query",
    "candidate_ids",
    "candidate_vectors",
    "k",
)
WINDOW_EXPERIMENT_ID = "ch11.overlapping_token_windows"
WORKER_EXPERIMENT_ID = "ch12.worker_capacity_sizing"
WORKER_PARAMETER_KEYS: tuple[str, ...] = (
    "arrival_rate",
    "service_rate_per_worker",
    "worker_count",
    "target_utilization_bps",
)
WORKFLOW_EXPERIMENT_ID = "ch16.bounded_workflow_simulation"
WORKFLOW_PARAMETER_KEYS: tuple[str, ...] = (
    "deadline_ticks",
    "execution_budget",
    "execution_cost",
    "stages",
    "stage_count",
)
WINDOW_PARAMETER_KEYS: tuple[str, ...] = (
    "source_id",
    "token_ids",
    "w",
    "o",
)
CAPABILITY_EXPERIMENT_ID = "ch07.capability_retention_gates"
CAPABILITY_PARAMETER_KEYS: tuple[str, ...] = (
    "base_scores",
    "adapted_scores",
    "tiny_threshold",
    "base_target",
    "adapted_target",
    "minimum_target_gain",
    "minimum_retention",
    "required_behavior",
    "component_count",
)
MOCK_EXPERIMENT_ID = "ch08.mock_agent_loop"
BOUNDED_EXPERIMENT_ID = "ch08.bounded_retry_diagnostic"
BOUNDED_PARAMETER_KEYS: tuple[str, ...] = (
    "outcomes",
    "max_steps",
    "budget",
    "max_retries",
)
DISCOUNT_EXPERIMENT_ID = "ch09.discount_proposal_verification"
DISPATCH_EXPERIMENT_ID = "ch10.typed_tool_dispatch"
DISPATCH_PARAMETER_KEYS: tuple[str, ...] = (
    "tool_name",
    "argument_keys",
    "argument_tags",
    "argument_literals",
    "argument_count",
)
DISCOUNT_PARAMETER_KEYS: tuple[str, ...] = (
    "base_cents",
    "discount_bps",
    "proposed_final_cents",
)
GATED_EXPERIMENT_ID = "ch09.dependency_gated_tasks"
GATED_PARAMETER_KEYS: tuple[str, ...] = (
    "task_ids",
    "edges",
    "outcomes",
    "task_count",
)
MASKED_EXPERIMENT_ID = "ch09.masked_categorical_distribution"
MASKED_PARAMETER_KEYS: tuple[str, ...] = (
    "logits",
    "mask",
    "row_count",
)
REPAIR_EXPERIMENT_ID = "ch09.bounded_proposal_repair"
REPAIR_PARAMETER_KEYS: tuple[str, ...] = (
    "base_cents",
    "discount_bps",
    "initial_proposed_cents",
    "revisions",
    "max_revisions",
    "repair_budget",
    "script_count",
)
REDACTED_EXPERIMENT_ID = "ch10.redacted_tool_step_trace"
REDACTED_PARAMETER_KEYS: tuple[str, ...] = (
    "scenario",
    "start_ms",
    "end_ms",
)
RECOVERY_EXPERIMENT_ID = "ch10.bounded_timeout_recovery"
RECOVERY_PARAMETER_KEYS: tuple[str, ...] = (
    "response_script",
    "max_attempts",
    "call_budget",
    "request_key",
    "expected_source",
    "allow_cache_reuse",
    "allowed_cache_age",
    "cache_key",
    "cache_source",
    "cache_age",
)
SCOPED_EXPERIMENT_ID = "ch11.scoped_memory_read"
SCOPED_PARAMETER_KEYS: tuple[str, ...] = (
    "scope",
    "as_of",
)
PREFIX_EXPERIMENT_ID = "ch11.prefix_context_packing"
PREFIX_PARAMETER_KEYS: tuple[str, ...] = (
    "total_budget",
    "generation_reserve",
    "mandatory_prompt_cost",
    "evidence_ids",
    "evidence_costs",
)
PLANNER_EXPERIMENT_ID = "ch08.working_context_budget_planner"
PLANNER_PARAMETER_KEYS: tuple[str, ...] = (
    "capacity",
    "generation_reserve",
    "overhead",
    "items",
    "required",
)
MOCK_PARAMETER_KEYS: tuple[str, ...] = (
    "scenario",
    "allow_add",
    "max_steps",
    "budget",
)
LAYER_PARAMETER_KEYS: tuple[str, ...] = (
    "weights",
    "candidate_a",
    "candidate_b",
    "calibration",
    "held_out",
    "d_in",
    "d_out",
    "n_cal",
    "n_hold",
    "element_count",
)
STORAGE_EXPERIMENT_ID = "ch05.grouped_quantization_storage"
STREAM_EXPERIMENT_ID = "ch14.synthetic_stream_metrics"
STREAM_PARAMETER_KEYS: tuple[str, ...] = (
    "submission_ms",
    "close_ms",
    "events",
    "event_count",
)
THROUGHPUT_EXPERIMENT_ID = "ch14.windowed_token_throughput"
MEMORY_EXPERIMENT_ID = "ch14.memory_domain_capacity"
MEMORY_PARAMETER_KEYS: tuple[str, ...] = (
    "host",
    "device",
    "kv_span_mib",
)
BATCH_EXPERIMENT_ID = "ch14.continuous_batching_simulation"
BATCH_PARAMETER_KEYS: tuple[str, ...] = (
    "horizon_ticks",
    "max_active",
    "requests",
    "work_units",
)
SELECTION_EXPERIMENT_ID = "ch16.constrained_policy_selection"
SELECTION_PARAMETER_KEYS: tuple[str, ...] = (
    "max_cost_units",
    "max_latency_ms",
    "max_risk_units",
    "candidates",
    "candidate_count",
)
STAGE_EXPERIMENT_ID = "ch16.independent_stage_reliability"
STAGE_PARAMETER_KEYS: tuple[str, ...] = (
    "stages",
    "stage_count",
)
AUTHORITY_EXPERIMENT_ID = "ch15.context_authority_gate"
AUTHORITY_PARAMETER_KEYS: tuple[str, ...] = (
    "entries",
    "entry_count",
)
SLICE_EXPERIMENT_ID = "ch15.slice_error_rate_comparison"
SLICE_PARAMETER_KEYS: tuple[str, ...] = (
    "slices",
    "slice_count",
)
VIOLATION_EXPERIMENT_ID = "ch15.schema_violation_rate"
VIOLATION_PARAMETER_KEYS: tuple[str, ...] = (
    "total_responses",
    "invalid_responses",
)
RISK_EXPERIMENT_ID = "ch15.expected_additive_risk"
RISK_PARAMETER_KEYS: tuple[str, ...] = (
    "modes",
    "mode_count",
)
TICKET_EXPERIMENT_ID = "ch15.ticket_action_review_gate"
TICKET_PARAMETER_KEYS: tuple[str, ...] = (
    "role",
    "review",
    "ticket_id",
    "action",
    "priority",
    "requires_human_review",
    "proposal_count",
)
THROUGHPUT_PARAMETER_KEYS: tuple[str, ...] = (
    "window_start_ms",
    "window_end_ms",
    "requests",
    "request_count",
)
STORAGE_PARAMETER_KEYS: tuple[str, ...] = (
    "rows",
    "cols",
    "group_width",
    "bits",
    "scale_bytes",
    "zero_point_bytes",
    "baseline_bytes_per_weight",
    "weights",
    "group_count",
)
SYMMETRIC_PARAMETER_KEYS: tuple[str, ...] = (
    "weights",
    "bits",
    "group_width",
    "d_out",
    "d_in",
    "element_count",
)
AFFINE_PARAMETER_KEYS: tuple[str, ...] = (
    "values",
    "scale",
    "qmin",
    "qmax",
    "zero_point",
    "length",
)
DPO_EXPERIMENT_ID = "ch04.dpo_loss_diagnostic"
BUCKET_EXPERIMENT_ID = "ch06.topk_bucketed_kl"
BUCKET_PARAMETER_KEYS: tuple[str, ...] = (
    "teacher_logits",
    "student_logits",
    "teacher_vocab",
    "student_vocab",
    "k",
    "temperature",
    "vocab_size",
    "element_count",
)
PROJECTED_EXPERIMENT_ID = "ch06.projected_hidden_state_matching"
PROJECTED_PARAMETER_KEYS: tuple[str, ...] = (
    "teacher_hidden",
    "student_hidden",
    "projection",
    "mask",
    "epsilon",
    "positions",
    "teacher_width",
    "student_width",
    "active_count",
    "element_count",
)
DISTILLATION_EXPERIMENT_ID = "ch06.temperature_scaled_distillation"
DISTILLATION_PARAMETER_KEYS: tuple[str, ...] = (
    "teacher_logits",
    "student_logits",
    "teacher_vocab",
    "student_vocab",
    "targets",
    "mask",
    "temperature",
    "alpha",
    "positions",
    "vocab_size",
    "active_count",
    "element_count",
)
DPO_PARAMETER_KEYS: tuple[str, ...] = (
    "preferred_policy",
    "preferred_reference",
    "dispreferred_policy",
    "dispreferred_reference",
    "beta",
    "preferred_length",
    "dispreferred_length",
    "aggregate_length",
)
ETL_EXPERIMENT_ID = "ch16.staged_etl_simulation"
ETL_PARAMETER_KEYS: tuple[str, ...] = (
    "source_values",
    "steps",
    "final_check_passed",
    "source_count",
    "step_count",
)
CHECKPOINT_EXPERIMENT_ID = "ch03.checkpoint_scoring_comparison"
CHECKPOINT_PARAMETER_KEYS: tuple[str, ...] = (
    "steps",
    "substeps",
    "correct_substeps",
    "checkpoint_count",
    "item_count",
)
INDUCTION_EXPERIMENT_ID = "ch03.induction_pattern_completion"
UTF8_EXPERIMENT_ID = "ch04.utf8_byte_tokenizer_diagnostic"
UTF8_PARAMETER_KEYS: tuple[str, ...] = (
    "terms",
    "term_count",
)
MINHASH_EXPERIMENT_ID = "ch04.minhash_lsh_comparison"
MINHASH_PARAMETER_KEYS: tuple[str, ...] = (
    "documents",
    "shingle_width",
    "signature_length",
    "band_count",
    "threshold",
    "document_count",
)
PACKED_EXPERIMENT_ID = "ch04.packed_causal_sequences"
PACKED_PARAMETER_KEYS: tuple[str, ...] = (
    "token_ids",
    "sequence_lengths",
    "block_length",
    "pad_id",
    "sequence_count",
    "token_count",
    "block_count",
)
SCHEDULE_EXPERIMENT_ID = "ch04.learning_rate_schedule"
SCHEDULE_PARAMETER_KEYS: tuple[str, ...] = (
    "total_steps",
    "warmup_steps",
    "eta_min",
    "eta_max",
    "steps",
    "query_count",
)
ARITHMETIC_EXPERIMENT_ID = "ch04.synthetic_arithmetic_verification"
ARITHMETIC_PARAMETER_KEYS: tuple[str, ...] = (
    "rows",
    "row_count",
)
SOURCE_MIXTURE_EXPERIMENT_ID = "ch04.source_mixture_budget"
SOURCE_MIXTURE_PARAMETER_KEYS: tuple[str, ...] = (
    "masses",
    "alpha",
    "budget",
    "source_count",
)
INDUCTION_PARAMETER_KEYS: tuple[str, ...] = (
    "tokens",
    "length",
)
FEATURE_EXPERIMENT_ID = "ch03.feature_superposition"
FEATURE_PARAMETER_KEYS: tuple[str, ...] = (
    "dictionary",
    "activities",
    "dimension",
    "feature_count",
    "case_count",
)
NLL_PARAMETER_KEYS: tuple[str, ...] = (
    "tokens",
    "logits",
    "mask",
    "token_count",
    "vocab_size",
)
KV_PARITY_PARAMETER_KEYS: tuple[str, ...] = (
    "x",
    "w_q",
    "w_k",
    "w_v",
    "prefix_length",
    "rope",
    "token_count",
    "model_dimension",
    "key_dimension",
    "value_dimension",
)
CELL_PARAMETER_KEYS: tuple[str, ...] = (
    "x",
    "ln1_gamma",
    "ln1_beta",
    "ln1_epsilon",
    "ln2_gamma",
    "ln2_beta",
    "ln2_epsilon",
    "w_q",
    "w_k",
    "w_v",
    "w_o",
    "w1",
    "b1",
    "w2",
    "b2",
    "rope",
    "token_count",
    "head_count",
    "model_dimension",
    "key_dimension",
    "value_dimension",
    "hidden_dimension",
)
FFN_PARAMETER_KEYS: tuple[str, ...] = (
    "x",
    "w1",
    "b1",
    "w2",
    "b2",
    "token_count",
    "model_dimension",
    "hidden_dimension",
)
NORMALIZATION_PARAMETER_KEYS: tuple[str, ...] = (
    "variant",
    "x",
    "gamma",
    "beta",
    "epsilon",
    "token_count",
    "model_dimension",
)
ROPE_PARAMETER_KEYS: tuple[str, ...] = (
    "u",
    "v",
    "query_position",
    "key_position",
    "vector_width",
)
MULTI_HEAD_PARAMETER_KEYS: tuple[str, ...] = (
    "x",
    "w_q",
    "w_k",
    "w_v",
    "w_o",
    "head_count",
    "token_count",
    "model_dimension",
    "key_dimension",
    "value_dimension",
    "concatenated_dimension",
)
ATTENTION_PARAMETER_KEYS: tuple[str, ...] = (
    "x",
    "w_q",
    "w_k",
    "w_v",
    "token_count",
    "model_dimension",
    "key_dimension",
    "value_dimension",
)
GQA_PARAMETER_KEYS: tuple[str, ...] = (
    "batch",
    "layers",
    "query_heads",
    "kv_heads",
    "head_dim",
    "bytes_per_element",
    "sequence_length",
    "window_size",
)
LATENCY_PARAMETER_KEYS: tuple[str, ...] = (
    "repeat_counts",
    "inference_ms",
    "tool_use_ms",
    "retrieval_ms",
    "other_ms",
    "group_count",
)
CASCADE_PARAMETER_KEYS: tuple[str, ...] = (
    "request_volume",
    "cost_unit",
    "route_ids",
    "basis_points",
    "complete_path_costs",
    "route_count",
)
FIXED_COMPUTE_PARAMETER_KEYS: tuple[str, ...] = (
    "compute_flops",
    "flops_per_parameter_token",
    "parameter_counts",
    "tokens_per_parameter",
    "sweep_count",
)
WEIGHT_PARAMETER_KEYS: tuple[str, ...] = (
    "resident_parameter_count",
    "bits_per_parameter",
    "kv_cache_bytes",
    "runtime_bytes",
    "usable_budget_bytes",
    "weight_overhead_bytes",
    "overhead_percent",
    "overhead_representation",
)
SCHEMA_ID = "utm.contracts"
SCHEMA_VERSION = "0.1.0"
