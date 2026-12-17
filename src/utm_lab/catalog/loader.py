"""Load the packaged catalog. Discovery is metadata-only."""

from importlib.resources import files

from utm_lab.contracts.descriptors import ExperimentDescriptor, UnitDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.serialize import parse_strict_json
from utm_lab.contracts.units import (
    ACCEPTANCE_EXPERIMENT_ID,
    ACCEPTANCE_PARAMETER_KEYS,
    ADHERENCE_EXPERIMENT_ID,
    ADHERENCE_PARAMETER_KEYS,
    AFFINE_EXPERIMENT_ID,
    AFFINE_PARAMETER_KEYS,
    AGGREGATION_EXPERIMENT_ID,
    AGGREGATION_PARAMETER_KEYS,
    ARITHMETIC_EXPERIMENT_ID,
    ARITHMETIC_PARAMETER_KEYS,
    ATTENTION_EXPERIMENT_ID,
    ATTENTION_PARAMETER_KEYS,
    AUTHORITY_EXPERIMENT_ID,
    AUTHORITY_PARAMETER_KEYS,
    BATCH_EXPERIMENT_ID,
    BATCH_PARAMETER_KEYS,
    BOUNDED_EXPERIMENT_ID,
    BOUNDED_PARAMETER_KEYS,
    BUCKET_EXPERIMENT_ID,
    BUCKET_PARAMETER_KEYS,
    CACHE_EXPERIMENT_ID,
    CACHE_PARAMETER_KEYS,
    CANARY_EXPERIMENT_ID,
    CANARY_PARAMETER_KEYS,
    CAPABILITY_EXPERIMENT_ID,
    CAPABILITY_PARAMETER_KEYS,
    CASCADE_EXPERIMENT_ID,
    CASCADE_PARAMETER_KEYS,
    CATEGORICAL_EXPERIMENT_ID,
    CATEGORICAL_PARAMETER_KEYS,
    CELL_EXPERIMENT_ID,
    CELL_PARAMETER_KEYS,
    CHAIN_EXPERIMENT_ID,
    CHAIN_PARAMETER_KEYS,
    CHAPTER1_EXPERIMENT_ID,
    CHAPTER1_PARAMETER_KEYS,
    CHECKPOINT_EXPERIMENT_ID,
    CHECKPOINT_PARAMETER_KEYS,
    CIRCUIT_BREAKER_EXPERIMENT_ID,
    CIRCUIT_BREAKER_PARAMETER_KEYS,
    COMPOSITE_EXPERIMENT_ID,
    COMPOSITE_PARAMETER_KEYS,
    CONSISTENCY_EXPERIMENT_ID,
    CONSISTENCY_PARAMETER_KEYS,
    COSINE_EXPERIMENT_ID,
    COSINE_PARAMETER_KEYS,
    DISCOUNT_EXPERIMENT_ID,
    DISCOUNT_PARAMETER_KEYS,
    DISPATCH_EXPERIMENT_ID,
    DISPATCH_PARAMETER_KEYS,
    DISTILLATION_EXPERIMENT_ID,
    DISTILLATION_PARAMETER_KEYS,
    DPO_EXPERIMENT_ID,
    DPO_PARAMETER_KEYS,
    EPISODE_SUCCESS_EXPERIMENT_ID,
    EPISODE_SUCCESS_PARAMETER_KEYS,
    ETL_EXPERIMENT_ID,
    ETL_PARAMETER_KEYS,
    FACTORIZATION_EXPERIMENT_ID,
    FACTORIZATION_PARAMETER_KEYS,
    FEATURE_EXPERIMENT_ID,
    FEATURE_PARAMETER_KEYS,
    FEEDBACK_EXPERIMENT_ID,
    FEEDBACK_PARAMETER_KEYS,
    FFN_EXPERIMENT_ID,
    FFN_PARAMETER_KEYS,
    FIXED_COMPUTE_EXPERIMENT_ID,
    FIXED_COMPUTE_PARAMETER_KEYS,
    FUSION_EXPERIMENT_ID,
    FUSION_PARAMETER_KEYS,
    GATED_EXPERIMENT_ID,
    GATED_PARAMETER_KEYS,
    GATEWAY_EXPERIMENT_ID,
    GATEWAY_PARAMETER_KEYS,
    GQA_EXPERIMENT_ID,
    GQA_PARAMETER_KEYS,
    HARDWARE_EXPERIMENT_ID,
    HARDWARE_PARAMETER_KEYS,
    IMAGE_EXPERIMENT_ID,
    IMAGE_PARAMETER_KEYS,
    INDUCTION_EXPERIMENT_ID,
    INDUCTION_PARAMETER_KEYS,
    INFORMATION_EXPERIMENT_ID,
    INFORMATION_PARAMETER_KEYS,
    JOINT_EXPERIMENT_ID,
    JOINT_PARAMETER_KEYS,
    KV_PARITY_EXPERIMENT_ID,
    KV_PARITY_PARAMETER_KEYS,
    LATENCY_BUDGET_EXPERIMENT_ID,
    LATENCY_BUDGET_PARAMETER_KEYS,
    LATENCY_EXPERIMENT_ID,
    LATENCY_PARAMETER_KEYS,
    LATENCY_SUMMARY_EXPERIMENT_ID,
    LATENCY_SUMMARY_PARAMETER_KEYS,
    LAYER_EXPERIMENT_ID,
    LAYER_PARAMETER_KEYS,
    LEDGER_EXPERIMENT_ID,
    LEDGER_PARAMETER_KEYS,
    LINEAGE_EXPERIMENT_ID,
    LINEAGE_PARAMETER_KEYS,
    LINEAR_EXPERIMENT_ID,
    LINEAR_PARAMETER_KEYS,
    LORA_EXPERIMENT_ID,
    LORA_PARAMETER_KEYS,
    MANIFEST_EXPERIMENT_ID,
    MANIFEST_PARAMETER_KEYS,
    MAPPING_EXPERIMENT_ID,
    MAPPING_PARAMETER_KEYS,
    MASKED_EXPERIMENT_ID,
    MASKED_PARAMETER_KEYS,
    MEMORY_EXPERIMENT_ID,
    MEMORY_PARAMETER_KEYS,
    MINHASH_EXPERIMENT_ID,
    MINHASH_PARAMETER_KEYS,
    MOCK_EXPERIMENT_ID,
    MOCK_PARAMETER_KEYS,
    MOMENTS_EXPERIMENT_ID,
    MOMENTS_PARAMETER_KEYS,
    MULTI_HEAD_EXPERIMENT_ID,
    MULTI_HEAD_PARAMETER_KEYS,
    NLL_EXPERIMENT_ID,
    NLL_PARAMETER_KEYS,
    NORMALIZATION_EXPERIMENT_ID,
    NORMALIZATION_PARAMETER_KEYS,
    NORMATIVE_UNITS,
    PACKED_EXPERIMENT_ID,
    PACKED_PARAMETER_KEYS,
    PENALIZED_EXPERIMENT_ID,
    PENALIZED_PARAMETER_KEYS,
    PLANNER_EXPERIMENT_ID,
    PLANNER_PARAMETER_KEYS,
    PREFIX_EXPERIMENT_ID,
    PREFIX_PARAMETER_KEYS,
    PRODUCT_EXPERIMENT_ID,
    PRODUCT_PARAMETER_KEYS,
    PROJECTED_EXPERIMENT_ID,
    PROJECTED_PARAMETER_KEYS,
    PROJECTION_EXPERIMENT_ID,
    PROJECTION_PARAMETER_KEYS,
    PROXY_EXPERIMENT_ID,
    PROXY_PARAMETER_KEYS,
    RECOVERY_EXPERIMENT_ID,
    RECOVERY_PARAMETER_KEYS,
    REDACTED_EXPERIMENT_ID,
    REDACTED_PARAMETER_KEYS,
    REPAIR_EXPERIMENT_ID,
    REPAIR_PARAMETER_KEYS,
    RETRAIN_EXPERIMENT_ID,
    RETRAIN_PARAMETER_KEYS,
    RETRIEVAL_EXPERIMENT_ID,
    RETRIEVAL_PARAMETER_KEYS,
    RISK_EXPERIMENT_ID,
    RISK_PARAMETER_KEYS,
    ROPE_EXPERIMENT_ID,
    ROPE_PARAMETER_KEYS,
    ROTATION_EXPERIMENT_ID,
    ROTATION_PARAMETER_KEYS,
    ROUTE_EXPERIMENT_ID,
    ROUTE_PARAMETER_KEYS,
    SCHEDULE_EXPERIMENT_ID,
    SCHEDULE_PARAMETER_KEYS,
    SCHEMA_ID,
    SCHEMA_VERSION,
    SCOPED_EXPERIMENT_ID,
    SCOPED_PARAMETER_KEYS,
    SELECTION_EXPERIMENT_ID,
    SELECTION_PARAMETER_KEYS,
    SETS_EXPERIMENT_ID,
    SETS_PARAMETER_KEYS,
    SLICE_EXPERIMENT_ID,
    SLICE_PARAMETER_KEYS,
    SNAPSHOT_EXPERIMENT_ID,
    SNAPSHOT_PARAMETER_KEYS,
    SOFTMAX_EXPERIMENT_ID,
    SOFTMAX_PARAMETER_KEYS,
    SOURCE_MIXTURE_EXPERIMENT_ID,
    SOURCE_MIXTURE_PARAMETER_KEYS,
    STAGE_EXPERIMENT_ID,
    STAGE_PARAMETER_KEYS,
    STORAGE_EXPERIMENT_ID,
    STORAGE_PARAMETER_KEYS,
    STREAM_EXPERIMENT_ID,
    STREAM_PARAMETER_KEYS,
    SYMMETRIC_EXPERIMENT_ID,
    SYMMETRIC_PARAMETER_KEYS,
    THROUGHPUT_EXPERIMENT_ID,
    THROUGHPUT_PARAMETER_KEYS,
    TICKET_EXPERIMENT_ID,
    TICKET_PARAMETER_KEYS,
    UTF8_EXPERIMENT_ID,
    UTF8_PARAMETER_KEYS,
    UTILITY_EXPERIMENT_ID,
    UTILITY_PARAMETER_KEYS,
    VALIDATION_EXPERIMENT_ID,
    VALIDATION_PARAMETER_KEYS,
    VECTOR_EXPERIMENT_ID,
    VECTOR_PARAMETER_KEYS,
    VIOLATION_EXPERIMENT_ID,
    VIOLATION_PARAMETER_KEYS,
    WEIGHT_EXPERIMENT_ID,
    WEIGHT_PARAMETER_KEYS,
    WEIGHTED_EXPERIMENT_ID,
    WEIGHTED_PARAMETER_KEYS,
    WINDOW_EXPERIMENT_ID,
    WINDOW_PARAMETER_KEYS,
    WORKER_EXPERIMENT_ID,
    WORKER_PARAMETER_KEYS,
    WORKFLOW_EXPERIMENT_ID,
    WORKFLOW_PARAMETER_KEYS,
)


class Catalog:
    def __init__(
        self,
        units: tuple[UnitDescriptor, ...],
        experiments: tuple[ExperimentDescriptor, ...],
    ) -> None:
        self.units = units
        self.experiments = experiments
        self._by_id = {experiment.experiment_id: experiment for experiment in experiments}

    def discover(self) -> tuple[ExperimentDescriptor, ...]:
        return self.experiments

    def resolve_handler(self, experiment_id: str) -> None:
        self._refuse(experiment_id)

    def execute(self, experiment_id: str) -> None:
        self._refuse(experiment_id)

    def _refuse(self, experiment_id: str) -> None:
        experiment = self._by_id.get(experiment_id)
        if experiment is None or experiment.availability != "available":
            raise ContractViolation(
                "UNKNOWN_EXPERIMENT",
                "planned experiments cannot be executed",
            )
        raise ContractViolation(
            "UNKNOWN_EXPERIMENT",
            "catalog discovery does not execute a handler",
        )


def load_catalog() -> Catalog:
    resource = files("utm_lab.catalog").joinpath("data", "catalog.json")
    payload = parse_strict_json(resource.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ContractViolation("OUTPUT_CONTRACT", "catalog payload must be an object")
    if payload.get("schema_id") != SCHEMA_ID:
        raise ContractViolation("OUTPUT_CONTRACT", "catalog schema id mismatch")
    if payload.get("contract_schema_version") != SCHEMA_VERSION:
        raise ContractViolation("OUTPUT_CONTRACT", "catalog schema version mismatch")
    raw_units = payload.get("units")
    raw_experiments = payload.get("experiments")
    if not isinstance(raw_units, list) or not isinstance(raw_experiments, list):
        raise ContractViolation("OUTPUT_CONTRACT", "catalog lists are missing")
    units = tuple(UnitDescriptor.model_validate(item) for item in raw_units)
    experiments = tuple(ExperimentDescriptor.model_validate(item) for item in raw_experiments)
    _require_normative_units(units)
    _require_chapter1_slice(experiments)
    return Catalog(units, experiments)


def _require_normative_units(units: tuple[UnitDescriptor, ...]) -> None:
    if len(units) != len(NORMATIVE_UNITS):
        raise ContractViolation("OUTPUT_CONTRACT", "catalog must contain the 21 V15 units")
    orders = [unit.display_order for unit in units]
    if orders != list(range(1, len(NORMATIVE_UNITS) + 1)):
        raise ContractViolation("OUTPUT_CONTRACT", "unit display order is not book order")
    if len({unit.unit_id for unit in units}) != len(units):
        raise ContractViolation("OUTPUT_CONTRACT", "unit ids must be unique")
    for unit, expected in zip(units, NORMATIVE_UNITS, strict=True):
        if unit.unit_id != expected.unit_id or unit.title != expected.title:
            raise ContractViolation("OUTPUT_CONTRACT", "unit id or title drifted from V15")
        if (
            unit.printed_pages.start != expected.page_start
            or unit.printed_pages.end != expected.page_end
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "unit page range drifted from V15")


def _require_chapter1_slice(experiments: tuple[ExperimentDescriptor, ...]) -> None:
    by_id = {item.experiment_id: item for item in experiments}
    if set(by_id) != {
        CHAPTER1_EXPERIMENT_ID,
        WEIGHT_EXPERIMENT_ID,
        FIXED_COMPUTE_EXPERIMENT_ID,
        LATENCY_EXPERIMENT_ID,
        CASCADE_EXPERIMENT_ID,
        GATED_EXPERIMENT_ID,
        MASKED_EXPERIMENT_ID,
        REPAIR_EXPERIMENT_ID,
        GQA_EXPERIMENT_ID,
        HARDWARE_EXPERIMENT_ID,
        MAPPING_EXPERIMENT_ID,
        SETS_EXPERIMENT_ID,
        ATTENTION_EXPERIMENT_ID,
        MULTI_HEAD_EXPERIMENT_ID,
        ROPE_EXPERIMENT_ID,
        ROTATION_EXPERIMENT_ID,
        AGGREGATION_EXPERIMENT_ID,
        PRODUCT_EXPERIMENT_ID,
        LINEAR_EXPERIMENT_ID,
        IMAGE_EXPERIMENT_ID,
        PROJECTION_EXPERIMENT_ID,
        LEDGER_EXPERIMENT_ID,
        CATEGORICAL_EXPERIMENT_ID,
        JOINT_EXPERIMENT_ID,
        MOMENTS_EXPERIMENT_ID,
        INFORMATION_EXPERIMENT_ID,
        SOFTMAX_EXPERIMENT_ID,
        FACTORIZATION_EXPERIMENT_ID,
        ROUTE_EXPERIMENT_ID,
        NORMALIZATION_EXPERIMENT_ID,
        FFN_EXPERIMENT_ID,
        CELL_EXPERIMENT_ID,
        KV_PARITY_EXPERIMENT_ID,
        NLL_EXPERIMENT_ID,
        FEATURE_EXPERIMENT_ID,
        CHECKPOINT_EXPERIMENT_ID,
        INDUCTION_EXPERIMENT_ID,
        UTF8_EXPERIMENT_ID,
        UTILITY_EXPERIMENT_ID,
        VALIDATION_EXPERIMENT_ID,
        VECTOR_EXPERIMENT_ID,
        MINHASH_EXPERIMENT_ID,
        SOURCE_MIXTURE_EXPERIMENT_ID,
        ARITHMETIC_EXPERIMENT_ID,
        SCHEDULE_EXPERIMENT_ID,
        PACKED_EXPERIMENT_ID,
        DPO_EXPERIMENT_ID,
        AFFINE_EXPERIMENT_ID,
        SYMMETRIC_EXPERIMENT_ID,
        STORAGE_EXPERIMENT_ID,
        LAYER_EXPERIMENT_ID,
        LATENCY_SUMMARY_EXPERIMENT_ID,
        DISTILLATION_EXPERIMENT_ID,
        BUCKET_EXPERIMENT_ID,
        PROJECTED_EXPERIMENT_ID,
        PROXY_EXPERIMENT_ID,
        LORA_EXPERIMENT_ID,
        WEIGHTED_EXPERIMENT_ID,
        CAPABILITY_EXPERIMENT_ID,
        MOCK_EXPERIMENT_ID,
        BOUNDED_EXPERIMENT_ID,
        PLANNER_EXPERIMENT_ID,
        DISCOUNT_EXPERIMENT_ID,
        DISPATCH_EXPERIMENT_ID,
        CHAIN_EXPERIMENT_ID,
        RECOVERY_EXPERIMENT_ID,
        REDACTED_EXPERIMENT_ID,
        WINDOW_EXPERIMENT_ID,
        COSINE_EXPERIMENT_ID,
        FUSION_EXPERIMENT_ID,
        PREFIX_EXPERIMENT_ID,
        SCOPED_EXPERIMENT_ID,
        LATENCY_BUDGET_EXPERIMENT_ID,
        CACHE_EXPERIMENT_ID,
        WORKER_EXPERIMENT_ID,
        WORKFLOW_EXPERIMENT_ID,
        ETL_EXPERIMENT_ID,
        COMPOSITE_EXPERIMENT_ID,
        CIRCUIT_BREAKER_EXPERIMENT_ID,
        GATEWAY_EXPERIMENT_ID,
        MANIFEST_EXPERIMENT_ID,
        LINEAGE_EXPERIMENT_ID,
        SNAPSHOT_EXPERIMENT_ID,
        RETRAIN_EXPERIMENT_ID,
        RETRIEVAL_EXPERIMENT_ID,
        CONSISTENCY_EXPERIMENT_ID,
        EPISODE_SUCCESS_EXPERIMENT_ID,
        PENALIZED_EXPERIMENT_ID,
        ACCEPTANCE_EXPERIMENT_ID,
        ADHERENCE_EXPERIMENT_ID,
        CANARY_EXPERIMENT_ID,
        FEEDBACK_EXPERIMENT_ID,
        STREAM_EXPERIMENT_ID,
        THROUGHPUT_EXPERIMENT_ID,
        MEMORY_EXPERIMENT_ID,
        BATCH_EXPERIMENT_ID,
        TICKET_EXPERIMENT_ID,
        RISK_EXPERIMENT_ID,
        VIOLATION_EXPERIMENT_ID,
        SLICE_EXPERIMENT_ID,
        AUTHORITY_EXPERIMENT_ID,
        STAGE_EXPERIMENT_ID,
        SELECTION_EXPERIMENT_ID,
    }:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "the catalog must contain the packaged analytical experiments",
        )
    experiment = by_id[CHAPTER1_EXPERIMENT_ID]
    _require_weight_budget(by_id[WEIGHT_EXPERIMENT_ID])
    _require_fixed_compute(by_id[FIXED_COMPUTE_EXPERIMENT_ID])
    _require_episode_latency(by_id[LATENCY_EXPERIMENT_ID])
    _require_cascade_cost(by_id[CASCADE_EXPERIMENT_ID])
    _require_gqa_swa(by_id[GQA_EXPERIMENT_ID])
    _require_causal_attention(by_id[ATTENTION_EXPERIMENT_ID])
    _require_multi_head_attention(by_id[MULTI_HEAD_EXPERIMENT_ID])
    _require_rope_geometry(by_id[ROPE_EXPERIMENT_ID])
    _require_token_normalization(by_id[NORMALIZATION_EXPERIMENT_ID])
    _require_position_wise_ffn(by_id[FFN_EXPERIMENT_ID])
    _require_pre_norm_cell(by_id[CELL_EXPERIMENT_ID])
    _require_kv_cache_attention(by_id[KV_PARITY_EXPERIMENT_ID])
    _require_causal_nll(by_id[NLL_EXPERIMENT_ID])
    _require_feature_superposition(by_id[FEATURE_EXPERIMENT_ID])
    _require_checkpoint_scoring(by_id[CHECKPOINT_EXPERIMENT_ID])
    _require_induction_pattern(by_id[INDUCTION_EXPERIMENT_ID])
    _require_utf8_byte_tokenizer(by_id[UTF8_EXPERIMENT_ID])
    _require_minhash_lsh(by_id[MINHASH_EXPERIMENT_ID])
    _require_source_mixture(by_id[SOURCE_MIXTURE_EXPERIMENT_ID])
    _require_synthetic_arithmetic(by_id[ARITHMETIC_EXPERIMENT_ID])
    _require_learning_rate_schedule(by_id[SCHEDULE_EXPERIMENT_ID])
    _require_packed_causal_sequences(by_id[PACKED_EXPERIMENT_ID])
    _require_dpo_loss(by_id[DPO_EXPERIMENT_ID])
    _require_scalar_affine_quantization(by_id[AFFINE_EXPERIMENT_ID])
    _require_symmetric_granularity(by_id[SYMMETRIC_EXPERIMENT_ID])
    _require_grouped_quantization_storage(by_id[STORAGE_EXPERIMENT_ID])
    _require_layer_reconstruction_error(by_id[LAYER_EXPERIMENT_ID])
    _require_supplied_latency_summary(by_id[LATENCY_SUMMARY_EXPERIMENT_ID])
    _require_temperature_scaled_distillation(by_id[DISTILLATION_EXPERIMENT_ID])
    _require_topk_bucketed_kl(by_id[BUCKET_EXPERIMENT_ID])
    _require_projected_hidden_state_matching(by_id[PROJECTED_EXPERIMENT_ID])
    _require_lora_forward_merge(by_id[LORA_EXPERIMENT_ID])
    _require_weighted_lora_composition(by_id[WEIGHTED_EXPERIMENT_ID])
    _require_capability_retention(by_id[CAPABILITY_EXPERIMENT_ID])
    _require_mock_agent_loop(by_id[MOCK_EXPERIMENT_ID])
    _require_bounded_retry(by_id[BOUNDED_EXPERIMENT_ID])
    _require_working_context(by_id[PLANNER_EXPERIMENT_ID])
    _require_discount_proposal(by_id[DISCOUNT_EXPERIMENT_ID])
    _require_dependency_gated_tasks(by_id[GATED_EXPERIMENT_ID])
    _require_masked_categorical(by_id[MASKED_EXPERIMENT_ID])
    _require_bounded_proposal_repair(by_id[REPAIR_EXPERIMENT_ID])
    _require_typed_tool_dispatch(by_id[DISPATCH_EXPERIMENT_ID])
    _require_verified_tool_chain(by_id[CHAIN_EXPERIMENT_ID])
    _require_timeout_recovery(by_id[RECOVERY_EXPERIMENT_ID])
    _require_redacted_tool_step(by_id[REDACTED_EXPERIMENT_ID])
    _require_overlapping_windows(by_id[WINDOW_EXPERIMENT_ID])
    _require_cosine_ranking(by_id[COSINE_EXPERIMENT_ID])
    _require_reciprocal_rank_fusion(by_id[FUSION_EXPERIMENT_ID])
    _require_prefix_packing(by_id[PREFIX_EXPERIMENT_ID])
    _require_scoped_memory(by_id[SCOPED_EXPERIMENT_ID])
    _require_latency_budget(by_id[LATENCY_BUDGET_EXPERIMENT_ID])
    _require_cache_latency(by_id[CACHE_EXPERIMENT_ID])
    _require_worker_capacity(by_id[WORKER_EXPERIMENT_ID])
    _require_circuit_breaker(by_id[CIRCUIT_BREAKER_EXPERIMENT_ID])
    _require_gateway_route(by_id[GATEWAY_EXPERIMENT_ID])
    _require_release_manifest(by_id[MANIFEST_EXPERIMENT_ID])
    _require_registry_lineage(by_id[LINEAGE_EXPERIMENT_ID])
    _require_dataset_snapshot(by_id[SNAPSHOT_EXPERIMENT_ID])
    _require_retraining_review(by_id[RETRAIN_EXPERIMENT_ID])
    _require_release_acceptance(by_id[ACCEPTANCE_EXPERIMENT_ID])
    _require_canary_promotion(by_id[CANARY_EXPERIMENT_ID])
    _require_feedback_coverage(by_id[FEEDBACK_EXPERIMENT_ID])
    _require_synthetic_stream(by_id[STREAM_EXPERIMENT_ID])
    _require_windowed_throughput(by_id[THROUGHPUT_EXPERIMENT_ID])
    _require_memory_domain(by_id[MEMORY_EXPERIMENT_ID])
    _require_continuous_batching(by_id[BATCH_EXPERIMENT_ID])
    _require_ticket_action(by_id[TICKET_EXPERIMENT_ID])
    _require_expected_risk(by_id[RISK_EXPERIMENT_ID])
    _require_schema_violation(by_id[VIOLATION_EXPERIMENT_ID])
    _require_slice_error_rates(by_id[SLICE_EXPERIMENT_ID])
    _require_context_authority(by_id[AUTHORITY_EXPERIMENT_ID])
    _require_stage_reliability(by_id[STAGE_EXPERIMENT_ID])
    _require_policy_selection(by_id[SELECTION_EXPERIMENT_ID])
    _require_bounded_workflow(by_id[WORKFLOW_EXPERIMENT_ID])
    _require_staged_etl(by_id[ETL_EXPERIMENT_ID])
    _require_composite_score(by_id[COMPOSITE_EXPERIMENT_ID])
    _require_plan_adherence(by_id[ADHERENCE_EXPERIMENT_ID])
    _require_ranking_metrics(by_id[RETRIEVAL_EXPERIMENT_ID])
    _require_run_consistency(by_id[CONSISTENCY_EXPERIMENT_ID])
    _require_episode_success(by_id[EPISODE_SUCCESS_EXPERIMENT_ID])
    _require_penalized_score(by_id[PENALIZED_EXPERIMENT_ID])
    _require_utility_per_joule(by_id[UTILITY_EXPERIMENT_ID])
    _require_route_selection(by_id[ROUTE_EXPERIMENT_ID])
    _require_proposal_validation(by_id[VALIDATION_EXPERIMENT_ID])
    _require_team_latency(by_id[PROXY_EXPERIMENT_ID])
    _require_hardware_tradeoff(by_id[HARDWARE_EXPERIMENT_ID])
    _require_finite_mapping(by_id[MAPPING_EXPERIMENT_ID])
    _require_finite_sets(by_id[SETS_EXPERIMENT_ID])
    _require_vector_distance(by_id[VECTOR_EXPERIMENT_ID])
    _require_planar_rotation(by_id[ROTATION_EXPERIMENT_ID])
    _require_indexed_aggregation(by_id[AGGREGATION_EXPERIMENT_ID])
    _require_rectangular_product(by_id[PRODUCT_EXPERIMENT_ID])
    _require_linear_map(by_id[LINEAR_EXPERIMENT_ID])
    _require_image_kernel(by_id[IMAGE_EXPERIMENT_ID])
    _require_vector_projection(by_id[PROJECTION_EXPERIMENT_ID])
    _require_qkv_ledger(by_id[LEDGER_EXPERIMENT_ID])
    _require_categorical_mass(by_id[CATEGORICAL_EXPERIMENT_ID])
    _require_joint_mass(by_id[JOINT_EXPERIMENT_ID])
    _require_population_moments(by_id[MOMENTS_EXPERIMENT_ID])
    _require_information_measures(by_id[INFORMATION_EXPERIMENT_ID])
    _require_temperature_softmax(by_id[SOFTMAX_EXPERIMENT_ID])
    _require_sequence_factorization(by_id[FACTORIZATION_EXPERIMENT_ID])
    if experiment.availability != "available":
        raise ContractViolation("UNKNOWN_EXPERIMENT", "the Chapter 1 slice must be available")
    if experiment.supported_modes != ("A",):
        raise ContractViolation("CAPABILITY_UNAVAILABLE", "the slice is mode A only")
    if experiment.primary_unit_id != "Chapter_01":
        raise ContractViolation("OUTPUT_CONTRACT", "primary unit must be Chapter_01")
    if experiment.related_unit_ids != ("Chapter_02",):
        raise ContractViolation("OUTPUT_CONTRACT", "related units must be Chapter_02 only")
    specs = {spec.key: spec for spec in experiment.parameter_specs}
    if tuple(specs) != CHAPTER1_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "Chapter 1 parameters drifted")
    expected_defaults = {
        "layers": 12,
        "kv_heads": 4,
        "head_dim": 64,
        "batch": 1,
        "cached_tokens": 512,
        "bytes_per_element": 2,
    }
    for key, default in expected_defaults.items():
        spec = specs[key]
        if (
            spec.type != "int"
            or spec.nullable
            or not spec.has_default
            or spec.default != default
            or not spec.required
        ):
            raise ContractViolation("INVALID_PARAMETER", f"{key} is not a required positive int")


def _require_weight_budget(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0":
        raise ContractViolation("OUTPUT_CONTRACT", "weight budget version drifted")
    if experiment.availability != "available":
        raise ContractViolation("UNKNOWN_EXPERIMENT", "the weight budget slice must be available")
    if experiment.supported_modes != ("A",):
        raise ContractViolation("CAPABILITY_UNAVAILABLE", "the weight budget slice is mode A only")
    if experiment.primary_unit_id != "Chapter_01":
        raise ContractViolation("OUTPUT_CONTRACT", "weight budget primary unit must be Chapter_01")
    if experiment.related_unit_ids != ():
        raise ContractViolation("OUTPUT_CONTRACT", "weight budget has no related unit")
    keys = tuple(spec.key for spec in experiment.parameter_specs)
    if keys != WEIGHT_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "weight budget parameters drifted")
    if experiment.limits.product_parameter_keys != ("bits_per_parameter",):
        raise ContractViolation("INVALID_PARAMETER", "weight budget product cap drifted")
    refs = experiment.source_refs
    if len(refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "weight budget source attribution drifted")
    first, second = refs
    if (
        first.section_label != "C01-M03 Weight and memory budget"
        or first.printed_pages.start != 4
        or first.printed_pages.end != 5
        or first.source_revision != "V15"
        or second.section_label != "C01-M03 Weight and memory budget"
        or second.printed_pages.start != 13
        or second.printed_pages.end != 13
        or second.source_revision != "V15"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "weight budget source attribution drifted")


def _require_fixed_compute(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "fixed compute descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_01":
        raise ContractViolation("OUTPUT_CONTRACT", "fixed compute must be Chapter 1 mode A")
    keys = tuple(spec.key for spec in experiment.parameter_specs)
    if keys != FIXED_COMPUTE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "fixed compute parameters drifted")
    if experiment.limits.product_parameter_keys != ("sweep_count",):
        raise ContractViolation("INVALID_PARAMETER", "fixed compute sweep cap drifted")
    if experiment.limits.max_parameter_product != 32:
        raise ContractViolation("INVALID_PARAMETER", "fixed compute sweep cap drifted")
    sweep = next(spec for spec in experiment.parameter_specs if spec.key == "parameter_counts")
    if sweep.max_length != 32:
        raise ContractViolation("INVALID_PARAMETER", "fixed compute sweep length drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "fixed compute source attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C01-M01 Figure 1.1"
        or source.printed_pages.start != 2
        or source.printed_pages.end != 3
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_01"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "fixed compute source attribution drifted")


def _require_episode_latency(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "episode latency descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_01":
        raise ContractViolation("OUTPUT_CONTRACT", "episode latency must be Chapter 1 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != LATENCY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "episode latency parameters drifted")
    if experiment.limits.product_parameter_keys != ("group_count",):
        raise ContractViolation("INVALID_PARAMETER", "episode latency group cap drifted")
    if experiment.limits.max_parameter_product != 32:
        raise ContractViolation("INVALID_PARAMETER", "episode latency group cap drifted")
    groups = next(spec for spec in experiment.parameter_specs if spec.key == "repeat_counts")
    if groups.max_length != 32:
        raise ContractViolation("INVALID_PARAMETER", "episode latency group length drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "episode latency source attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C01-M02 Sequential episode latency"
        or first.printed_pages.start != 3
        or first.printed_pages.end != 3
        or second.section_label != "C01-M02 Sequential episode latency"
        or second.printed_pages.start != 12
        or second.printed_pages.end != 12
        or first.source_revision != "V15"
        or second.source_revision != "V15"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "episode latency source attribution drifted")


def _require_cascade_cost(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "cascade cost descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_01":
        raise ContractViolation("OUTPUT_CONTRACT", "cascade cost must be Chapter 1 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != CASCADE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "cascade cost parameters drifted")
    if experiment.limits.product_parameter_keys != ("route_count",):
        raise ContractViolation("INVALID_PARAMETER", "cascade cost route cap drifted")
    if experiment.limits.max_parameter_product != 32:
        raise ContractViolation("INVALID_PARAMETER", "cascade cost route cap drifted")
    routes = next(spec for spec in experiment.parameter_specs if spec.key == "route_ids")
    if routes.max_length != 32:
        raise ContractViolation("INVALID_PARAMETER", "cascade cost route length drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "cascade cost source attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C01-M05 Expected cascade cost"
        or source.printed_pages.start != 7
        or source.printed_pages.end != 10
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_01"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "cascade cost source attribution drifted")


def _require_gqa_swa(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "GQA comparison descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_01":
        raise ContractViolation("OUTPUT_CONTRACT", "GQA comparison must be Chapter 1 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != GQA_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "GQA comparison parameters drifted")
    if experiment.limits.product_parameter_keys != ("bytes_per_element",):
        raise ContractViolation("INVALID_PARAMETER", "GQA comparison product cap drifted")
    if experiment.limits.max_parameter_product != 1_000_000:
        raise ContractViolation("INVALID_PARAMETER", "GQA comparison product cap drifted")
    sequence = next(spec for spec in experiment.parameter_specs if spec.key == "sequence_length")
    if sequence.maximum != 65_536:
        raise ContractViolation("INVALID_PARAMETER", "GQA comparison sequence bound drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "GQA comparison source attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C01-M04 GQA and sliding-window attention"
        or source.printed_pages.start != 5
        or source.printed_pages.end != 6
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_01"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "GQA comparison source attribution drifted")


def _require_causal_attention(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "causal attention descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_02":
        raise ContractViolation("OUTPUT_CONTRACT", "causal attention must be Chapter 2 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != ATTENTION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "causal attention parameters drifted")
    if experiment.limits.product_parameter_keys != ("token_count",):
        raise ContractViolation("INVALID_PARAMETER", "causal attention token cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "causal attention token cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "causal attention source attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C02-M01/M02/M03 Single-head causal self-attention"
        or first.printed_pages.start != 23
        or first.printed_pages.end != 35
        or second.section_label != "C02-M01/M02/M03 Value projection"
        or second.printed_pages.start != 44
        or second.printed_pages.end != 46
        or second.correction_ids != ("PC-029", "PC-044")
        or first.source_revision != "V15"
        or second.source_revision != "V15"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "causal attention source attribution drifted")


def _require_multi_head_attention(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "multi-head attention descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_02":
        raise ContractViolation("OUTPUT_CONTRACT", "multi-head attention must be Chapter 2 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != MULTI_HEAD_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "multi-head attention parameters drifted")
    if experiment.limits.product_parameter_keys != ("head_count",):
        raise ContractViolation("INVALID_PARAMETER", "multi-head attention head cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "multi-head attention head cap drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "multi-head attention source attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "Chapter 2 §3 Figure 2.6 Multi-head attention"
        or source.printed_pages.start != 35
        or source.printed_pages.end != 38
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_02"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "multi-head attention source attribution drifted")


def _require_rope_geometry(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "RoPE descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_02":
        raise ContractViolation("OUTPUT_CONTRACT", "RoPE must be Chapter 2 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != ROPE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "RoPE parameters drifted")
    if experiment.limits.product_parameter_keys != ("vector_width",):
        raise ContractViolation("INVALID_PARAMETER", "RoPE width cap drifted")
    if experiment.limits.max_parameter_product != 16:
        raise ContractViolation("INVALID_PARAMETER", "RoPE width cap drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "RoPE source attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C02-M04/M05 Chapter 2 §4 Figures 2.7-2.8 RoPE"
        or source.printed_pages.start != 38
        or source.printed_pages.end != 43
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_02"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "RoPE source attribution drifted")


def _require_token_normalization(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "normalization descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_02":
        raise ContractViolation("OUTPUT_CONTRACT", "normalization must be Chapter 2 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != NORMALIZATION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "normalization parameters drifted")
    if experiment.limits.product_parameter_keys != ("token_count",):
        raise ContractViolation("INVALID_PARAMETER", "normalization row cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "normalization row cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "normalization source attribution drifted")
    layer, rms = experiment.source_refs
    if (
        layer.section_label != "C02-M06 Chapter 2 §5 LayerNorm"
        or layer.printed_pages.start != 43
        or layer.printed_pages.end != 44
        or rms.section_label != "C02-M06 RMSNorm derived variant"
        or rms.printed_pages.start != 44
        or rms.printed_pages.end != 44
        or layer.source_revision != "V15"
        or rms.source_revision != "V15"
        or layer.unit_id != "Chapter_02"
        or rms.unit_id != "Chapter_02"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "normalization source attribution drifted")


def _require_position_wise_ffn(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "feed-forward descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_02":
        raise ContractViolation("OUTPUT_CONTRACT", "feed-forward network must be Chapter 2 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != FFN_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "feed-forward parameters drifted")
    if experiment.limits.product_parameter_keys != ("token_count",):
        raise ContractViolation("INVALID_PARAMETER", "feed-forward row cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "feed-forward row cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "feed-forward source attribution drifted")
    stages, rows = experiment.source_refs
    if (
        stages.section_label != "C02-W01 Chapter 2 §5 stages 10-11 Position-wise FFN"
        or stages.printed_pages.start != 48
        or stages.printed_pages.end != 49
        or rows.section_label != "C02-W01 Chapter 2 §6 Row-local FFN"
        or rows.printed_pages.start != 52
        or rows.printed_pages.end != 53
        or stages.source_revision != "V15"
        or rows.source_revision != "V15"
        or stages.unit_id != "Chapter_02"
        or rows.unit_id != "Chapter_02"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "feed-forward source attribution drifted")


def _require_pre_norm_cell(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "pre-norm cell descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_02":
        raise ContractViolation("OUTPUT_CONTRACT", "pre-norm cell must be Chapter 2 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != CELL_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "pre-norm cell parameters drifted")
    if experiment.limits.product_parameter_keys != ("token_count",):
        raise ContractViolation("INVALID_PARAMETER", "pre-norm cell row cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "pre-norm cell row cap drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "pre-norm cell source attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C02-W01 Chapter 2 §5 Figure 2.10 Pre-norm cell"
        or source.printed_pages.start != 48
        or source.printed_pages.end != 49
        or source.correction_ids != ("PC-048", "PC-049")
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_02"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "pre-norm cell source attribution drifted")


def _require_kv_cache_attention(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "kv-cache attention descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_02":
        raise ContractViolation("OUTPUT_CONTRACT", "kv-cache attention must be Chapter 2 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != KV_PARITY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "kv-cache attention parameters drifted")
    if experiment.limits.product_parameter_keys != ("token_count",):
        raise ContractViolation("INVALID_PARAMETER", "kv-cache attention row cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "kv-cache attention row cap drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "kv-cache attention source attribution drifted")
    execution, scores, rope = experiment.source_refs
    if (
        execution.section_label != "C02-W02 Chapter 2 §5 Full versus incremental execution"
        or execution.printed_pages.start != 43
        or execution.printed_pages.end != 52
        or scores.section_label != "C02-M03 causal scaled scores"
        or scores.printed_pages.start != 23
        or scores.printed_pages.end != 35
        or rope.section_label != "C02-M04/M05 Chapter 2 §4 Figures 2.7-2.8 RoPE"
        or rope.printed_pages.start != 38
        or rope.printed_pages.end != 43
        or execution.source_revision != "V15"
        or scores.source_revision != "V15"
        or rope.source_revision != "V15"
        or execution.unit_id != "Chapter_02"
        or scores.unit_id != "Chapter_02"
        or rope.unit_id != "Chapter_02"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "kv-cache attention source attribution drifted")


def _require_causal_nll(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "causal NLL descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_03":
        raise ContractViolation("OUTPUT_CONTRACT", "causal NLL must be Chapter 3 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != NLL_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "causal NLL parameters drifted")
    if experiment.limits.product_parameter_keys != ("token_count",):
        raise ContractViolation("INVALID_PARAMETER", "causal NLL length cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "causal NLL length cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "causal NLL source attribution drifted")
    nll, entropy = experiment.source_refs
    if (
        nll.section_label != "C03-M01 causal next-token NLL"
        or nll.printed_pages.start != 67
        or nll.printed_pages.end != 67
        or entropy.section_label != "C03-M02 predictive entropy"
        or entropy.printed_pages.start != 68
        or entropy.printed_pages.end != 68
        or nll.source_revision != "V15"
        or entropy.source_revision != "V15"
        or nll.unit_id != "Chapter_03"
        or entropy.unit_id != "Chapter_03"
        or nll.correction_ids != ()
        or entropy.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "causal NLL source attribution drifted")


def _require_feature_superposition(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "feature superposition descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_03":
        raise ContractViolation("OUTPUT_CONTRACT", "feature superposition must be Chapter 3 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != FEATURE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "feature superposition parameters drifted")
    if experiment.limits.product_parameter_keys != ("feature_count",):
        raise ContractViolation("INVALID_PARAMETER", "feature superposition cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "feature superposition cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "feature superposition source attribution drifted")
    section, figure = experiment.source_refs
    if (
        section.section_label != "C03-M04 Chapter 3 §4 Tied linear readout"
        or section.printed_pages.start != 70
        or section.printed_pages.end != 72
        or figure.section_label != "Figure 3.8 qualitative superposition context"
        or figure.printed_pages.start != 78
        or figure.printed_pages.end != 78
        or section.source_revision != "V15"
        or figure.source_revision != "V15"
        or section.unit_id != "Chapter_03"
        or figure.unit_id != "Chapter_03"
        or section.correction_ids != ()
        or figure.correction_ids != ()
    ):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "feature superposition source attribution drifted",
        )


def _require_checkpoint_scoring(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "checkpoint scoring descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_03":
        raise ContractViolation("OUTPUT_CONTRACT", "checkpoint scoring must be Chapter 3 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != CHECKPOINT_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "checkpoint scoring parameters drifted")
    if experiment.limits.product_parameter_keys != ("checkpoint_count",):
        raise ContractViolation("INVALID_PARAMETER", "checkpoint scoring cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "checkpoint scoring cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "checkpoint scoring source attribution drifted")
    early, later = experiment.source_refs
    if (
        early.section_label != "C03-W01 Checkpoint measurement dependence"
        or early.printed_pages.start != 64
        or early.printed_pages.end != 66
        or later.section_label != "C03-W01 Checkpoint scoring illustration"
        or later.printed_pages.start != 75
        or later.printed_pages.end != 76
        or early.source_revision != "V15"
        or later.source_revision != "V15"
        or early.unit_id != "Chapter_03"
        or later.unit_id != "Chapter_03"
        or early.correction_ids != ()
        or later.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "checkpoint scoring source attribution drifted")


def _require_induction_pattern(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "induction pattern descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_03":
        raise ContractViolation("OUTPUT_CONTRACT", "induction pattern must be Chapter 3 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != INDUCTION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "induction pattern parameters drifted")
    if experiment.limits.product_parameter_keys != ("length",):
        raise ContractViolation("INVALID_PARAMETER", "induction pattern length cap drifted")
    if experiment.limits.max_parameter_product != 16:
        raise ContractViolation("INVALID_PARAMETER", "induction pattern length cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "induction pattern source attribution drifted")
    section, figure = experiment.source_refs
    if (
        section.section_label != "C03-W03 Chapter 3 §6 Induction pattern completion"
        or section.printed_pages.start != 76
        or section.printed_pages.end != 77
        or figure.section_label != "Figure 3.7 qualitative pattern context"
        or figure.printed_pages.start != 77
        or figure.printed_pages.end != 77
        or section.source_revision != "V15"
        or figure.source_revision != "V15"
        or section.unit_id != "Chapter_03"
        or figure.unit_id != "Chapter_03"
        or section.correction_ids != ()
        or figure.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "induction pattern source attribution drifted")


def _require_utf8_byte_tokenizer(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "UTF-8 tokenizer descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_04":
        raise ContractViolation("OUTPUT_CONTRACT", "UTF-8 tokenizer must be Chapter 4 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != UTF8_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "UTF-8 tokenizer parameters drifted")
    if experiment.limits.product_parameter_keys != ("term_count",):
        raise ContractViolation("INVALID_PARAMETER", "UTF-8 tokenizer cap drifted")
    if experiment.limits.max_parameter_product != 6:
        raise ContractViolation("INVALID_PARAMETER", "UTF-8 tokenizer cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "UTF-8 tokenizer source attribution drifted")
    section, code = experiment.source_refs
    if (
        section.section_label != "C04-W01 UTF-8 byte tokenizer"
        or section.printed_pages.start != 88
        or section.printed_pages.end != 90
        or section.code_ids != ()
        or code.section_label != "Code 4.1.py UTF-8 byte tokenizer"
        or code.printed_pages.start != 89
        or code.printed_pages.end != 90
        or code.code_ids != ("Code 4.1.py",)
        or section.source_revision != "V15"
        or code.source_revision != "V15"
        or section.unit_id != "Chapter_04"
        or code.unit_id != "Chapter_04"
        or section.implementation_class != "supplementary"
        or code.implementation_class != "supplementary"
        or section.correction_ids != ()
        or code.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "UTF-8 tokenizer source attribution drifted")


def _require_minhash_lsh(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "MinHash descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_04":
        raise ContractViolation("OUTPUT_CONTRACT", "MinHash must be Chapter 4 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != MINHASH_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "MinHash parameters drifted")
    if experiment.limits.product_parameter_keys != ("document_count",):
        raise ContractViolation("INVALID_PARAMETER", "MinHash cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "MinHash cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "MinHash source attribution drifted")
    section, code = experiment.source_refs
    if (
        section.section_label != "C04-M03 MinHash and LSH"
        or section.printed_pages.start != 93
        or section.printed_pages.end != 95
        or section.code_ids != ()
        or code.section_label != "Code 4.3.py MinHash and LSH"
        or code.printed_pages.start != 93
        or code.printed_pages.end != 95
        or code.code_ids != ("Code 4.3.py",)
        or section.source_revision != "V15"
        or code.source_revision != "V15"
        or section.unit_id != "Chapter_04"
        or code.unit_id != "Chapter_04"
        or section.implementation_class != "supplementary"
        or code.implementation_class != "supplementary"
        or section.correction_ids != ()
        or code.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "MinHash source attribution drifted")


def _require_source_mixture(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "source mixture descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_04":
        raise ContractViolation("OUTPUT_CONTRACT", "source mixture must be Chapter 4 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != SOURCE_MIXTURE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "source mixture parameters drifted")
    if experiment.limits.product_parameter_keys != ("source_count",):
        raise ContractViolation("INVALID_PARAMETER", "source mixture cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "source mixture cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "source mixture attribution drifted")
    section, method = experiment.source_refs
    if (
        section.section_label != "C04-M04 Source mixture probabilities"
        or section.printed_pages.start != 96
        or section.printed_pages.end != 97
        or section.code_ids != ()
        or method.section_label != "Largest-remainder integer apportionment"
        or method.printed_pages.start != 96
        or method.printed_pages.end != 97
        or method.code_ids != ()
        or section.source_revision != "V15"
        or method.source_revision != "V15"
        or section.unit_id != "Chapter_04"
        or method.unit_id != "Chapter_04"
        or section.implementation_class != "supplementary"
        or method.implementation_class != "supplementary"
        or section.correction_ids != ()
        or method.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "source mixture attribution drifted")


def _require_synthetic_arithmetic(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "arithmetic verification descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_04":
        raise ContractViolation("OUTPUT_CONTRACT", "arithmetic verification must be Chapter 4 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != ARITHMETIC_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "arithmetic verification parameters drifted")
    if experiment.limits.product_parameter_keys != ("row_count",):
        raise ContractViolation("INVALID_PARAMETER", "arithmetic verification cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "arithmetic verification cap drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "arithmetic verification attribution drifted")
    section, code, figure = experiment.source_refs
    if (
        section.section_label != "C04-W04 Synthetic arithmetic proposals"
        or section.printed_pages.start != 99
        or section.printed_pages.end != 101
        or section.code_ids != ()
        or code.section_label != "Code 4.5.py Synthetic arithmetic proposals"
        or code.printed_pages.start != 99
        or code.printed_pages.end != 101
        or code.code_ids != ("Code 4.5.py",)
        or figure.section_label != "Figure 4.4 Synthetic data pipeline"
        or figure.printed_pages.start != 99
        or figure.printed_pages.end != 101
        or figure.code_ids != ()
        or section.source_revision != "V15"
        or code.source_revision != "V15"
        or figure.source_revision != "V15"
        or section.unit_id != "Chapter_04"
        or code.unit_id != "Chapter_04"
        or figure.unit_id != "Chapter_04"
        or section.implementation_class != "supplementary"
        or code.implementation_class != "supplementary"
        or figure.implementation_class != "supplementary"
        or section.correction_ids != ()
        or code.correction_ids != ()
        or figure.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "arithmetic verification attribution drifted")


def _require_learning_rate_schedule(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "learning-rate descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_04":
        raise ContractViolation("OUTPUT_CONTRACT", "learning-rate schedule must be Chapter 4 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != SCHEDULE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "learning-rate parameters drifted")
    if experiment.limits.product_parameter_keys != ("query_count",):
        raise ContractViolation("INVALID_PARAMETER", "learning-rate cap drifted")
    if experiment.limits.max_parameter_product != 12:
        raise ContractViolation("INVALID_PARAMETER", "learning-rate cap drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "learning-rate attribution drifted")
    section = experiment.source_refs[0]
    if (
        section.section_label != "C04-M05 Linear warmup and cosine learning rate"
        or section.printed_pages.start != 103
        or section.printed_pages.end != 103
        or section.code_ids != ()
        or section.source_revision != "V15"
        or section.unit_id != "Chapter_04"
        or section.implementation_class != "supplementary"
        or section.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "learning-rate attribution drifted")


def _require_packed_causal_sequences(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "packed-sequence descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_04":
        raise ContractViolation("OUTPUT_CONTRACT", "packed sequences must be Chapter 4 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != PACKED_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "packed-sequence parameters drifted")
    if experiment.limits.product_parameter_keys != ("sequence_count",):
        raise ContractViolation("INVALID_PARAMETER", "packed-sequence cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "packed-sequence cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "packed-sequence attribution drifted")
    section, code = experiment.source_refs
    if (
        section.section_label != "C04-W05 Packed causal sequences"
        or section.printed_pages.start != 104
        or section.printed_pages.end != 106
        or section.code_ids != ()
        or code.section_label != "Code 4.6.py Packed causal sequences"
        or code.printed_pages.start != 104
        or code.printed_pages.end != 106
        or code.code_ids != ("Code 4.6.py",)
        or section.source_revision != "V15"
        or code.source_revision != "V15"
        or section.unit_id != "Chapter_04"
        or code.unit_id != "Chapter_04"
        or section.implementation_class != "supplementary"
        or code.implementation_class != "supplementary"
        or section.correction_ids != ()
        or code.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "packed-sequence attribution drifted")


def _require_dpo_loss(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "DPO descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_04":
        raise ContractViolation("OUTPUT_CONTRACT", "DPO loss must be Chapter 4 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != DPO_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "DPO parameters drifted")
    if experiment.limits.product_parameter_keys != ("aggregate_length",):
        raise ContractViolation("INVALID_PARAMETER", "DPO cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "DPO cap drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "DPO attribution drifted")
    section = experiment.source_refs[0]
    if (
        section.section_label != "C04-M07 Single-pair DPO loss"
        or section.printed_pages.start != 107
        or section.printed_pages.end != 108
        or section.code_ids != ()
        or section.correction_ids != ("PC-108",)
        or section.source_revision != "V15"
        or section.unit_id != "Chapter_04"
        or section.implementation_class != "supplementary"
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "DPO attribution drifted")


def _require_scalar_affine_quantization(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "affine descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_05":
        raise ContractViolation("OUTPUT_CONTRACT", "affine quantization must be Chapter 5 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != AFFINE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "affine parameters drifted")
    if experiment.limits.product_parameter_keys != ("length",):
        raise ContractViolation("INVALID_PARAMETER", "affine cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "affine cap drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "affine attribution drifted")
    section, figure = experiment.source_refs
    if (
        section.section_label != "C05-M01 Scalar affine quantization"
        or section.printed_pages.start != 117
        or section.printed_pages.end != 118
        or section.code_ids != ()
        or figure.section_label != "Figure 5.2 Scalar affine quantization"
        or figure.printed_pages.start != 117
        or figure.printed_pages.end != 118
        or figure.code_ids != ()
        or section.source_revision != "V15"
        or figure.source_revision != "V15"
        or section.unit_id != "Chapter_05"
        or figure.unit_id != "Chapter_05"
        or section.implementation_class != "supplementary"
        or figure.implementation_class != "supplementary"
        or section.correction_ids != ()
        or figure.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "affine attribution drifted")


def _require_symmetric_granularity(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "symmetric descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_05":
        raise ContractViolation("OUTPUT_CONTRACT", "symmetric granularity must be Chapter 5 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != SYMMETRIC_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "symmetric parameters drifted")
    if experiment.limits.product_parameter_keys != ("element_count",):
        raise ContractViolation("INVALID_PARAMETER", "symmetric cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "symmetric cap drifted")
    if not any("derived" in assumption.casefold() for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "symmetric calibration attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "symmetric attribution drifted")
    section, figure = experiment.source_refs
    if (
        section.section_label != "C05-M02 Symmetric quantization granularity"
        or section.printed_pages.start != 119
        or section.printed_pages.end != 120
        or section.code_ids != ()
        or figure.section_label != "Figure 5.3 Symmetric quantization granularity"
        or figure.printed_pages.start != 119
        or figure.printed_pages.end != 120
        or figure.code_ids != ()
        or section.source_revision != "V15"
        or figure.source_revision != "V15"
        or section.unit_id != "Chapter_05"
        or figure.unit_id != "Chapter_05"
        or section.implementation_class != "supplementary"
        or figure.implementation_class != "supplementary"
        or section.correction_ids != ()
        or figure.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "symmetric attribution drifted")


def _require_grouped_quantization_storage(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "storage descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_05":
        raise ContractViolation("OUTPUT_CONTRACT", "grouped storage must be Chapter 5 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != STORAGE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "storage parameters drifted")
    if experiment.limits.product_parameter_keys != ("weights",):
        raise ContractViolation("INVALID_PARAMETER", "storage cap drifted")
    if experiment.limits.max_parameter_product != 16:
        raise ContractViolation("INVALID_PARAMETER", "storage cap drifted")
    if not any("derived" in assumption.casefold() for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "storage layout attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "storage attribution drifted")
    section, storage = experiment.source_refs
    if (
        section.section_label != "C05-M02 Symmetric quantization granularity"
        or section.printed_pages.start != 119
        or section.printed_pages.end != 120
        or section.code_ids != ()
        or storage.section_label != "C05-M03 Grouped quantization storage"
        or storage.printed_pages.start != 120
        or storage.printed_pages.end != 122
        or storage.code_ids != ()
        or section.source_revision != "V15"
        or storage.source_revision != "V15"
        or section.unit_id != "Chapter_05"
        or storage.unit_id != "Chapter_05"
        or section.implementation_class != "supplementary"
        or storage.implementation_class != "supplementary"
        or section.correction_ids != ()
        or storage.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "storage attribution drifted")


def _require_layer_reconstruction_error(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "layer descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_05":
        raise ContractViolation("OUTPUT_CONTRACT", "layer reconstruction must be Chapter 5 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != LAYER_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "layer parameters drifted")
    if experiment.limits.product_parameter_keys != ("element_count",):
        raise ContractViolation("INVALID_PARAMETER", "layer cap drifted")
    if experiment.limits.max_parameter_product != 40:
        raise ContractViolation("INVALID_PARAMETER", "layer cap drifted")
    if not any("derived" in assumption.casefold() for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "layer identity attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "layer attribution drifted")
    section, figure = experiment.source_refs
    if (
        section.section_label != "C05-M04 Layer-local reconstruction error"
        or section.printed_pages.start != 122
        or section.printed_pages.end != 124
        or section.code_ids != ()
        or figure.section_label != "Figure 5.4 Layer-output reconstruction error"
        or figure.printed_pages.start != 122
        or figure.printed_pages.end != 124
        or figure.code_ids != ()
        or section.source_revision != "V15"
        or figure.source_revision != "V15"
        or section.unit_id != "Chapter_05"
        or figure.unit_id != "Chapter_05"
        or section.implementation_class != "supplementary"
        or figure.implementation_class != "supplementary"
        or section.correction_ids != ()
        or figure.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "layer attribution drifted")


def _require_supplied_latency_summary(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "latency-summary descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_05":
        raise ContractViolation("OUTPUT_CONTRACT", "latency summary must be Chapter 5 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != LATENCY_SUMMARY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "latency-summary parameters drifted")
    if experiment.limits.product_parameter_keys != ("sample_count",):
        raise ContractViolation("INVALID_PARAMETER", "latency-summary cap drifted")
    if experiment.limits.max_parameter_product != 24:
        raise ContractViolation("INVALID_PARAMETER", "latency-summary cap drifted")
    if not any("nearest-rank" in assumption.casefold() for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "latency percentile attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "latency-summary attribution drifted")
    section, code = experiment.source_refs
    if (
        section.section_label != "C05-W02 Supplied latency summary"
        or section.printed_pages.start != 129
        or section.printed_pages.end != 130
        or section.code_ids != ()
        or code.section_label != "Code 5.2.py Supplied latency summary"
        or code.printed_pages.start != 129
        or code.printed_pages.end != 130
        or code.code_ids != ("Code 5.2.py",)
        or section.source_revision != "V15"
        or code.source_revision != "V15"
        or section.unit_id != "Chapter_05"
        or code.unit_id != "Chapter_05"
        or section.implementation_class != "supplementary"
        or code.implementation_class != "supplementary"
        or section.correction_ids != ()
        or code.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "latency-summary attribution drifted")


def _require_temperature_scaled_distillation(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "distillation descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_06":
        raise ContractViolation("OUTPUT_CONTRACT", "distillation must be Chapter 6 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != DISTILLATION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "distillation parameters drifted")
    if experiment.limits.product_parameter_keys != ("element_count",):
        raise ContractViolation("INVALID_PARAMETER", "distillation cap drifted")
    if experiment.limits.max_parameter_product != 38:
        raise ContractViolation("INVALID_PARAMETER", "distillation cap drifted")
    if not any("forward kl" in assumption.casefold() for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "distillation direction drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "distillation attribution drifted")
    section, workshop = experiment.source_refs
    if (
        section.section_label != "C06-M02 Temperature-scaled distillation loss"
        or section.printed_pages.start != 141
        or section.printed_pages.end != 144
        or section.code_ids != ()
        or workshop.section_label != "C06-W01 Temperature-scaled distillation"
        or workshop.printed_pages.start != 139
        or workshop.printed_pages.end != 141
        or workshop.code_ids != ()
        or section.source_revision != "V15"
        or workshop.source_revision != "V15"
        or section.unit_id != "Chapter_06"
        or workshop.unit_id != "Chapter_06"
        or section.implementation_class != "supplementary"
        or workshop.implementation_class != "supplementary"
        or section.correction_ids != ()
        or workshop.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "distillation attribution drifted")


def _require_topk_bucketed_kl(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "bucketed-KL descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_06":
        raise ContractViolation("OUTPUT_CONTRACT", "bucketed KL must be Chapter 6 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != BUCKET_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "bucketed-KL parameters drifted")
    if experiment.limits.product_parameter_keys != ("element_count",):
        raise ContractViolation("INVALID_PARAMETER", "bucketed-KL cap drifted")
    if experiment.limits.max_parameter_product != 16:
        raise ContractViolation("INVALID_PARAMETER", "bucketed-KL cap drifted")
    if not any("logsumexp" in assumption.casefold() for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "bucketed residual attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "bucketed-KL attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C06-M03 Top-k bucketed forward KL"
        or first.printed_pages.start != 142
        or first.printed_pages.end != 142
        or second.section_label != "C06-M03 Top-k bucketed forward KL"
        or second.printed_pages.start != 150
        or second.printed_pages.end != 150
        or first.code_ids != ()
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_06"
        or second.unit_id != "Chapter_06"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "bucketed-KL attribution drifted")


def _require_projected_hidden_state_matching(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "projected-matching descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_06":
        raise ContractViolation("OUTPUT_CONTRACT", "projected matching must be Chapter 6 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != PROJECTED_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "projected-matching parameters drifted")
    if experiment.limits.product_parameter_keys != ("element_count",):
        raise ContractViolation("INVALID_PARAMETER", "projected-matching cap drifted")
    if experiment.limits.max_parameter_product != 32:
        raise ContractViolation("INVALID_PARAMETER", "projected-matching cap drifted")
    if not any("population" in assumption.casefold() for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "projected LayerNorm attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "projected-matching attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C06-M04 Projected hidden-state matching"
        or first.printed_pages.start != 144
        or first.printed_pages.end != 147
        or second.section_label != "Code 6.2.py hidden-state matching loss"
        or second.printed_pages.start != 152
        or second.printed_pages.end != 154
        or first.code_ids != ()
        or second.code_ids != ("Code 6.2.py",)
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_06"
        or second.unit_id != "Chapter_06"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "projected-matching attribution drifted")


def _require_lora_forward_merge(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "LoRA descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_07":
        raise ContractViolation("OUTPUT_CONTRACT", "LoRA must be Chapter 7 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != LORA_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "LoRA parameters drifted")
    if experiment.limits.product_parameter_keys != ("element_count",):
        raise ContractViolation("INVALID_PARAMETER", "LoRA cap drifted")
    if experiment.limits.max_parameter_product != 24:
        raise ContractViolation("INVALID_PARAMETER", "LoRA cap drifted")
    if not any("alpha/r" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "LoRA scaling attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "LoRA attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C07-M01 LoRA parameter counts"
        or first.printed_pages.start != 165
        or first.printed_pages.end != 166
        or second.section_label != "C07-M02 §2 Standard LoRA algebra"
        or second.printed_pages.start != 168
        or second.printed_pages.end != 173
        or first.code_ids != ()
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_07"
        or second.unit_id != "Chapter_07"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "LoRA attribution drifted")


def _require_weighted_lora_composition(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "weighted-LoRA descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_07":
        raise ContractViolation("OUTPUT_CONTRACT", "weighted LoRA must be Chapter 7 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != WEIGHTED_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "weighted-LoRA parameters drifted")
    if experiment.limits.product_parameter_keys != ("element_count",):
        raise ContractViolation("INVALID_PARAMETER", "weighted-LoRA cap drifted")
    if experiment.limits.max_parameter_product != 30:
        raise ContractViolation("INVALID_PARAMETER", "weighted-LoRA cap drifted")
    if not any("rank_bound" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "weighted rank-bound attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "weighted-LoRA attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "C07-M08 Weighted LoRA composition"
        or first.printed_pages.start != 175
        or first.printed_pages.end != 175
        or second.section_label != "Chapter 7 §4 Weighted adapter composition"
        or second.printed_pages.start != 174
        or second.printed_pages.end != 176
        or third.section_label != "Figure 7.5 illustrative context for Chapter 7 §4"
        or third.printed_pages.start != 174
        or third.printed_pages.end != 176
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_07"
        or second.unit_id != "Chapter_07"
        or third.unit_id != "Chapter_07"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "weighted-LoRA attribution drifted")


def _require_capability_retention(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "capability-retention descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_07":
        raise ContractViolation("OUTPUT_CONTRACT", "capability retention must be Chapter 7 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != CAPABILITY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "capability-retention parameters drifted")
    if experiment.limits.product_parameter_keys != ("component_count",):
        raise ContractViolation("INVALID_PARAMETER", "capability-retention cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "capability-retention cap drifted")
    if not any("higher-is-better" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "capability metric attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "capability-retention attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "C07-M10 Capability retention gates"
        or first.printed_pages.start != 177
        or first.printed_pages.end != 179
        or second.section_label != "Chapter 7 §5 Capability retention"
        or second.printed_pages.start != 177
        or second.printed_pages.end != 179
        or third.section_label != "Figure 7.6 Capability retention gates"
        or third.printed_pages.start != 179
        or third.printed_pages.end != 179
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_07"
        or second.unit_id != "Chapter_07"
        or third.unit_id != "Chapter_07"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "capability-retention attribution drifted")


def _require_mock_agent_loop(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "mock-agent descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_08":
        raise ContractViolation("OUTPUT_CONTRACT", "mock agent loop must be Chapter 8 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != MOCK_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "mock-agent parameters drifted")
    if experiment.limits.product_parameter_keys != ("max_steps",):
        raise ContractViolation("INVALID_PARAMETER", "mock-agent cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "mock-agent cap drifted")
    if not any("supplemental extensions" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "mock-agent supplemental attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "mock-agent attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "C08-W01 Bounded mock agent loop"
        or first.printed_pages.start != 191
        or first.printed_pages.end != 195
        or second.section_label != "C08-M02 Mock tool contract"
        or second.printed_pages.start != 194
        or second.printed_pages.end != 195
        or third.section_label != "Code 8.3.py Agent loop"
        or third.printed_pages.start != 202
        or third.printed_pages.end != 203
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ("Code 8.3.py",)
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_08"
        or second.unit_id != "Chapter_08"
        or third.unit_id != "Chapter_08"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "mock-agent attribution drifted")


def _require_bounded_retry(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "bounded-retry descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_08":
        raise ContractViolation("OUTPUT_CONTRACT", "bounded retry must be Chapter 8 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != BOUNDED_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "bounded-retry parameters drifted")
    if experiment.limits.product_parameter_keys != ("max_steps",):
        raise ContractViolation("INVALID_PARAMETER", "bounded-retry cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "bounded-retry cap drifted")
    if not any("supplemental extensions" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "bounded-retry supplemental attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "bounded-retry attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "Chapter 8 §2 C08-W01"
        or first.printed_pages.start != 191
        or first.printed_pages.end != 195
        or second.section_label != "Chapter 8 §2 C08-A02"
        or second.printed_pages.start != 191
        or second.printed_pages.end != 195
        or third.section_label != "Chapter 8 §2 C08-M02"
        or third.printed_pages.start != 194
        or third.printed_pages.end != 195
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_08"
        or second.unit_id != "Chapter_08"
        or third.unit_id != "Chapter_08"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "bounded-retry attribution drifted")


def _require_working_context(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "working-context descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_08":
        raise ContractViolation("OUTPUT_CONTRACT", "working context must be Chapter 8 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != PLANNER_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "working-context parameters drifted")
    if experiment.limits.product_parameter_keys != ("capacity",):
        raise ContractViolation("INVALID_PARAMETER", "working-context cap drifted")
    if experiment.limits.max_parameter_product != 14:
        raise ContractViolation("INVALID_PARAMETER", "working-context cap drifted")
    if not any(
        "greedy selection policy is supplementary" in assumption
        for assumption in experiment.assumptions
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "working-context supplementary attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "working-context attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C08-W03 Working-context budget"
        or first.printed_pages.start != 198
        or first.printed_pages.end != 199
        or second.section_label != "C08-A05 Figure 8.5"
        or second.printed_pages.start != 198
        or second.printed_pages.end != 198
        or first.code_ids != ()
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_08"
        or second.unit_id != "Chapter_08"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "working-context attribution drifted")


def _require_discount_proposal(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "discount descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_09":
        raise ContractViolation("OUTPUT_CONTRACT", "discount verification must be Chapter 9 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != DISCOUNT_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "discount parameters drifted")
    if experiment.limits.product_parameter_keys != ("base_cents",):
        raise ContractViolation("INVALID_PARAMETER", "discount cap drifted")
    if experiment.limits.max_parameter_product != 15_000:
        raise ContractViolation("INVALID_PARAMETER", "discount cap drifted")
    if not any("supplementary policies" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "discount supplementary attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "discount attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C09-A03 Discount calculation"
        or first.printed_pages.start != 215
        or first.printed_pages.end != 218
        or second.section_label != "Code 9.1.py"
        or second.printed_pages.start != 216
        or second.printed_pages.end != 216
        or first.code_ids != ()
        or second.code_ids != ("Code 9.1.py",)
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_09"
        or second.unit_id != "Chapter_09"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "discount attribution drifted")


def _require_dependency_gated_tasks(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "dependency-gated descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_09":
        raise ContractViolation("OUTPUT_CONTRACT", "dependency gating must be Chapter 9 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != GATED_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "dependency-gated parameters drifted")
    if experiment.limits.product_parameter_keys != ("task_count",):
        raise ContractViolation("INVALID_PARAMETER", "dependency-gated cap drifted")
    if experiment.limits.max_parameter_product != 6:
        raise ContractViolation("INVALID_PARAMETER", "dependency-gated cap drifted")
    if not any("C09-A07" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "dependency-gated attribution drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "dependency-gated attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "Chapter 9 §4 C09-A07"
        or source.printed_pages.start != 220
        or source.printed_pages.end != 221
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_09"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "dependency-gated attribution drifted")


def _require_masked_categorical(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "masked-categorical descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_09":
        raise ContractViolation("OUTPUT_CONTRACT", "masked categorical must be Chapter 9 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != MASKED_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "masked-categorical parameters drifted")
    if experiment.limits.product_parameter_keys != ("row_count",):
        raise ContractViolation("INVALID_PARAMETER", "masked-categorical cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "masked-categorical cap drifted")
    if not any("C09-M04" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "masked-categorical attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "masked-categorical attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "Chapter 9 §3 C09-M04"
        or first.printed_pages.start != 218
        or first.printed_pages.end != 218
        or second.section_label != "Chapter 9 solved exercise"
        or second.printed_pages.start != 223
        or second.printed_pages.end != 223
        or third.section_label != "Figure 9.5"
        or third.printed_pages.start != 219
        or third.printed_pages.end != 219
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_09"
        or second.unit_id != "Chapter_09"
        or third.unit_id != "Chapter_09"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "masked-categorical attribution drifted")


def _require_bounded_proposal_repair(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "proposal-repair descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_09":
        raise ContractViolation("OUTPUT_CONTRACT", "proposal repair must be Chapter 9 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != REPAIR_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "proposal-repair parameters drifted")
    if experiment.limits.product_parameter_keys != ("script_count",):
        raise ContractViolation("INVALID_PARAMETER", "proposal-repair cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "proposal-repair cap drifted")
    if not any("C09-M07" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "proposal-repair attribution drifted")
    if not any("supplementary policies" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "proposal-repair supplementary attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "proposal-repair attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "Chapter 9 §5 C09-M07"
        or first.printed_pages.start != 222
        or first.printed_pages.end != 222
        or second.section_label != "C09-A03 Discount calculation"
        or second.printed_pages.start != 215
        or second.printed_pages.end != 218
        or first.code_ids != ()
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_09"
        or second.unit_id != "Chapter_09"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "proposal-repair attribution drifted")


def _require_typed_tool_dispatch(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "typed-tool descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_10":
        raise ContractViolation("OUTPUT_CONTRACT", "typed tool dispatch must be Chapter 10 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != DISPATCH_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "typed-tool parameters drifted")
    if experiment.limits.product_parameter_keys != ("argument_count",):
        raise ContractViolation("INVALID_PARAMETER", "typed-tool cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "typed-tool cap drifted")
    if not any("C10-M01" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "typed-tool attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "typed-tool supplementary attribution drifted")
    if len(experiment.source_refs) != 4:
        raise ContractViolation("OUTPUT_CONTRACT", "typed-tool attribution drifted")
    first, second, third, fourth = experiment.source_refs
    if (
        first.section_label != "C10-M01 Tool use"
        or first.printed_pages.start != 229
        or first.printed_pages.end != 229
        or second.section_label != "Chapter 10 §2 C10-M02 C10-A02"
        or second.printed_pages.start != 230
        or second.printed_pages.end != 233
        or third.section_label != "Code 10.1.py"
        or third.printed_pages.start != 232
        or third.printed_pages.end != 232
        or fourth.section_label != "Code 10.8.pseudo"
        or fourth.printed_pages.start != 246
        or fourth.printed_pages.end != 246
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ("Code 10.1.py",)
        or fourth.code_ids != ("Code 10.8.pseudo",)
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or fourth.source_revision != "V15"
        or first.unit_id != "Chapter_10"
        or second.unit_id != "Chapter_10"
        or third.unit_id != "Chapter_10"
        or fourth.unit_id != "Chapter_10"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or fourth.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
        or fourth.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "typed-tool attribution drifted")


def _require_verified_tool_chain(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "verified-chain descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_10":
        raise ContractViolation("OUTPUT_CONTRACT", "verified tool chain must be Chapter 10 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != CHAIN_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "verified-chain parameters drifted")
    if experiment.limits.product_parameter_keys != ("customer_id",):
        raise ContractViolation("INVALID_PARAMETER", "verified-chain cap drifted")
    if experiment.limits.max_parameter_product != 1000:
        raise ContractViolation("INVALID_PARAMETER", "verified-chain cap drifted")
    if not any("C10-A04" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "verified-chain attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "verified-chain supplementary attribution drifted")
    if len(experiment.source_refs) != 4:
        raise ContractViolation("OUTPUT_CONTRACT", "verified-chain attribution drifted")
    first, second, third, fourth = experiment.source_refs
    if (
        first.section_label != "C10-A04"
        or first.printed_pages.start != 234
        or first.printed_pages.end != 234
        or second.section_label != "Figure 10.2"
        or second.printed_pages.start != 234
        or second.printed_pages.end != 234
        or third.section_label != "C10-A09"
        or third.printed_pages.start != 238
        or third.printed_pages.end != 238
        or fourth.section_label != "Code 10.4.py"
        or fourth.printed_pages.start != 238
        or fourth.printed_pages.end != 238
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ()
        or fourth.code_ids != ("Code 10.4.py",)
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or fourth.source_revision != "V15"
        or first.unit_id != "Chapter_10"
        or second.unit_id != "Chapter_10"
        or third.unit_id != "Chapter_10"
        or fourth.unit_id != "Chapter_10"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or fourth.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
        or fourth.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "verified-chain attribution drifted")


def _require_timeout_recovery(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "timeout-recovery descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_10":
        raise ContractViolation("OUTPUT_CONTRACT", "timeout recovery must be Chapter 10 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != RECOVERY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "timeout-recovery parameters drifted")
    if experiment.limits.product_parameter_keys != ("max_attempts",):
        raise ContractViolation("INVALID_PARAMETER", "timeout-recovery cap drifted")
    if experiment.limits.max_parameter_product != 2:
        raise ContractViolation("INVALID_PARAMETER", "timeout-recovery cap drifted")
    if not any("C10-A03" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "timeout-recovery attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "timeout-recovery supplementary attribution drifted")
    if len(experiment.source_refs) != 4:
        raise ContractViolation("OUTPUT_CONTRACT", "timeout-recovery attribution drifted")
    first, second, third, fourth = experiment.source_refs
    if (
        first.section_label != "C10-A03"
        or first.printed_pages.start != 233
        or first.printed_pages.end != 233
        or second.section_label != "C10-A07"
        or second.printed_pages.start != 236
        or second.printed_pages.end != 236
        or third.section_label != "Code 10.2.json"
        or third.printed_pages.start != 236
        or third.printed_pages.end != 236
        or fourth.section_label != "Solved timeout recovery exercise"
        or fourth.printed_pages.start != 246
        or fourth.printed_pages.end != 246
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ("Code 10.2.json",)
        or fourth.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or fourth.source_revision != "V15"
        or first.unit_id != "Chapter_10"
        or second.unit_id != "Chapter_10"
        or third.unit_id != "Chapter_10"
        or fourth.unit_id != "Chapter_10"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or fourth.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
        or fourth.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "timeout-recovery attribution drifted")


def _require_redacted_tool_step(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "redacted-trace descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_10":
        raise ContractViolation("OUTPUT_CONTRACT", "redacted tool trace must be Chapter 10 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != REDACTED_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "redacted-trace parameters drifted")
    if experiment.limits.product_parameter_keys != ("start_ms",):
        raise ContractViolation("INVALID_PARAMETER", "redacted-trace cap drifted")
    if experiment.limits.max_parameter_product != 1000:
        raise ContractViolation("INVALID_PARAMETER", "redacted-trace cap drifted")
    if not any("C10-A14" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "redacted-trace attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "redacted-trace supplementary attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "redacted-trace attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C10-A14"
        or first.printed_pages.start != 244
        or first.printed_pages.end != 244
        or second.section_label != "Code 10.6.py"
        or second.printed_pages.start != 244
        or second.printed_pages.end != 244
        or first.code_ids != ()
        or second.code_ids != ("Code 10.6.py",)
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_10"
        or second.unit_id != "Chapter_10"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "redacted-trace attribution drifted")


def _require_overlapping_windows(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "window descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_11":
        raise ContractViolation("OUTPUT_CONTRACT", "overlapping windows must be Chapter 11 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != WINDOW_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "window parameters drifted")
    if experiment.limits.product_parameter_keys != ("w",):
        raise ContractViolation("INVALID_PARAMETER", "window cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "window cap drifted")
    if not any("C11-A03" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "window attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "window supplementary attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "window attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "C11-A03"
        or first.printed_pages.start != 254
        or first.printed_pages.end != 258
        or second.section_label != "C11-A05"
        or second.printed_pages.start != 254
        or second.printed_pages.end != 258
        or third.section_label != "Code 11.1.py"
        or third.printed_pages.start != 257
        or third.printed_pages.end != 258
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ("Code 11.1.py",)
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_11"
        or second.unit_id != "Chapter_11"
        or third.unit_id != "Chapter_11"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "window attribution drifted")


def _require_cosine_ranking(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "cosine descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_11":
        raise ContractViolation("OUTPUT_CONTRACT", "cosine ranking must be Chapter 11 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != COSINE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "cosine parameters drifted")
    if experiment.limits.product_parameter_keys != ("k",):
        raise ContractViolation("INVALID_PARAMETER", "cosine cap drifted")
    if experiment.limits.max_parameter_product != 6:
        raise ContractViolation("INVALID_PARAMETER", "cosine cap drifted")
    if not any("C11-M01" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "cosine attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "cosine supplementary attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "cosine attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C11-M01"
        or first.printed_pages.start != 255
        or first.printed_pages.end != 255
        or second.section_label != "C11-M02"
        or second.printed_pages.start != 254
        or second.printed_pages.end != 258
        or first.code_ids != ()
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_11"
        or second.unit_id != "Chapter_11"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "cosine attribution drifted")


def _require_reciprocal_rank_fusion(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "fusion descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_11":
        raise ContractViolation("OUTPUT_CONTRACT", "reciprocal rank fusion must be Chapter 11 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != FUSION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "fusion parameters drifted")
    if experiment.limits.product_parameter_keys != ("k",):
        raise ContractViolation("INVALID_PARAMETER", "fusion cap drifted")
    if experiment.limits.max_parameter_product != 64:
        raise ContractViolation("INVALID_PARAMETER", "fusion cap drifted")
    if not any("C11-M03" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "fusion attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "fusion supplementary attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "fusion attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "C11-M03"
        or first.printed_pages.start != 260
        or first.printed_pages.end != 260
        or second.section_label != "C11-A07"
        or second.printed_pages.start != 262
        or second.printed_pages.end != 262
        or third.section_label != "Code 11.2.py"
        or third.printed_pages.start != 262
        or third.printed_pages.end != 262
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ("Code 11.2.py",)
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_11"
        or second.unit_id != "Chapter_11"
        or third.unit_id != "Chapter_11"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "fusion attribution drifted")


def _require_prefix_packing(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "prefix descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_11":
        raise ContractViolation("OUTPUT_CONTRACT", "prefix packing must be Chapter 11 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != PREFIX_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "prefix parameters drifted")
    if experiment.limits.product_parameter_keys != ("total_budget",):
        raise ContractViolation("INVALID_PARAMETER", "prefix cap drifted")
    if experiment.limits.max_parameter_product != 32:
        raise ContractViolation("INVALID_PARAMETER", "prefix cap drifted")
    if not any("C11-A13" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "prefix attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "prefix supplementary attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "prefix attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C11-A13"
        or first.printed_pages.start != 272
        or first.printed_pages.end != 272
        or second.section_label != "Code 11.3.py"
        or second.printed_pages.start != 272
        or second.printed_pages.end != 272
        or first.code_ids != ()
        or second.code_ids != ("Code 11.3.py",)
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_11"
        or second.unit_id != "Chapter_11"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "prefix attribution drifted")


def _require_scoped_memory(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "scoped descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_11":
        raise ContractViolation("OUTPUT_CONTRACT", "scoped memory must be Chapter 11 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != SCOPED_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "scoped parameters drifted")
    if experiment.limits.product_parameter_keys != ("as_of",):
        raise ContractViolation("INVALID_PARAMETER", "scoped cap drifted")
    if experiment.limits.max_parameter_product != 16:
        raise ContractViolation("INVALID_PARAMETER", "scoped cap drifted")
    if not any("C11-A10" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "scoped attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "scoped supplementary attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "scoped attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "C11-A10"
        or first.printed_pages.start != 265
        or first.printed_pages.end != 268
        or second.section_label != "C11-A11"
        or second.printed_pages.start != 265
        or second.printed_pages.end != 268
        or third.section_label != "Figure 11.4"
        or third.printed_pages.start != 268
        or third.printed_pages.end != 268
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_11"
        or second.unit_id != "Chapter_11"
        or third.unit_id != "Chapter_11"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "scoped attribution drifted")


def _require_latency_budget(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "latency budget descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_12":
        raise ContractViolation("OUTPUT_CONTRACT", "latency budget must be Chapter 12 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != LATENCY_BUDGET_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "latency budget parameters drifted")
    if experiment.limits.product_parameter_keys != ("retry_ms",):
        raise ContractViolation("INVALID_PARAMETER", "latency budget cap drifted")
    if experiment.limits.max_parameter_product != 32:
        raise ContractViolation("INVALID_PARAMETER", "latency budget cap drifted")
    if not any("C12-M01" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "latency budget attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "latency budget supplementary attribution drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "latency budget attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C12-M01"
        or source.printed_pages.start != 281
        or source.printed_pages.end != 281
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_12"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "latency budget attribution drifted")


def _require_cache_latency(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "cache latency descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_12":
        raise ContractViolation("OUTPUT_CONTRACT", "cache latency must be Chapter 12 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != CACHE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "cache latency parameters drifted")
    if experiment.limits.product_parameter_keys != ("target_ms",):
        raise ContractViolation("INVALID_PARAMETER", "cache latency cap drifted")
    if experiment.limits.max_parameter_product != 180:
        raise ContractViolation("INVALID_PARAMETER", "cache latency cap drifted")
    if not any("C12-M02" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "cache latency attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "cache latency supplementary attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "cache latency attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C12-M02"
        or first.printed_pages.start != 291
        or first.printed_pages.end != 291
        or second.section_label != "Solved exercise"
        or second.printed_pages.start != 299
        or second.printed_pages.end != 299
        or first.code_ids != ()
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_12"
        or second.unit_id != "Chapter_12"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "cache latency attribution drifted")


def _require_worker_capacity(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "worker capacity descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_12":
        raise ContractViolation("OUTPUT_CONTRACT", "worker capacity must be Chapter 12 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != WORKER_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "worker capacity parameters drifted")
    if experiment.limits.product_parameter_keys != ("arrival_rate",):
        raise ContractViolation("INVALID_PARAMETER", "worker capacity cap drifted")
    if experiment.limits.max_parameter_product != 64:
        raise ContractViolation("INVALID_PARAMETER", "worker capacity cap drifted")
    if not any("C12-M03" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "worker capacity attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "worker capacity supplementary attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "worker capacity attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C12-M03"
        or first.printed_pages.start != 291
        or first.printed_pages.end != 291
        or second.section_label != "Exercise"
        or second.printed_pages.start != 298
        or second.printed_pages.end != 299
        or first.code_ids != ()
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_12"
        or second.unit_id != "Chapter_12"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "worker capacity attribution drifted")


def _require_circuit_breaker(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "circuit breaker descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_12":
        raise ContractViolation("OUTPUT_CONTRACT", "circuit breaker must be Chapter 12 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != CIRCUIT_BREAKER_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "circuit breaker parameters drifted")
    if experiment.limits.product_parameter_keys != ("failure_threshold",):
        raise ContractViolation("INVALID_PARAMETER", "circuit breaker cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "circuit breaker cap drifted")
    if not any("C12-A08" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "circuit breaker attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "circuit breaker supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "circuit breaker attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C12-A08"
        or first.printed_pages.start != 290
        or first.printed_pages.end != 292
        or second.section_label != "Chapter 12 section 5"
        or second.printed_pages.start != 290
        or second.printed_pages.end != 292
        or first.code_ids != ()
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_12"
        or second.unit_id != "Chapter_12"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "circuit breaker attribution drifted")


def _require_gateway_route(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "gateway route descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_12":
        raise ContractViolation("OUTPUT_CONTRACT", "gateway route must be Chapter 12 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != GATEWAY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "gateway route parameters drifted")
    if experiment.limits.product_parameter_keys != ("input_length",):
        raise ContractViolation("INVALID_PARAMETER", "gateway route cap drifted")
    if experiment.limits.max_parameter_product != 32:
        raise ContractViolation("INVALID_PARAMETER", "gateway route cap drifted")
    if not any("C12-A04" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "gateway route attribution drifted")
    if not any("Code 12.2.py" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "gateway route attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "gateway route supplementary attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "gateway route attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "C12-A04"
        or first.printed_pages.start != 286
        or first.printed_pages.end != 288
        or second.section_label != "Chapter 12 section 3"
        or second.printed_pages.start != 286
        or second.printed_pages.end != 288
        or third.section_label != "C12-A12"
        or third.printed_pages.start != 296
        or third.printed_pages.end != 296
        or third.code_ids != ("Code 12.2.py",)
        or first.code_ids != ()
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_12"
        or second.unit_id != "Chapter_12"
        or third.unit_id != "Chapter_12"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "gateway route attribution drifted")


def _require_release_manifest(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "release manifest descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_13":
        raise ContractViolation("OUTPUT_CONTRACT", "release manifest must be Chapter 13 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != MANIFEST_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "release manifest parameters drifted")
    if experiment.limits.product_parameter_keys != ("component_count",):
        raise ContractViolation("INVALID_PARAMETER", "release manifest cap drifted")
    if experiment.limits.max_parameter_product != 6:
        raise ContractViolation("INVALID_PARAMETER", "release manifest cap drifted")
    if not any("C13-M01" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "release manifest attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "release manifest supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "release manifest attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C13-M01"
        or source.printed_pages.start != 305
        or source.printed_pages.end != 305
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_13"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "release manifest attribution drifted")


def _require_registry_lineage(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "registry lineage descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_13":
        raise ContractViolation("OUTPUT_CONTRACT", "registry lineage must be Chapter 13 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != LINEAGE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "registry lineage parameters drifted")
    if experiment.limits.product_parameter_keys != ("artifact_count",):
        raise ContractViolation("INVALID_PARAMETER", "registry lineage cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "registry lineage cap drifted")
    if not any("C13-A03" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "registry lineage attribution drifted")
    if not any("Code 13.1.yaml" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "registry lineage attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "registry lineage supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 4:
        raise ContractViolation("OUTPUT_CONTRACT", "registry lineage attribution drifted")
    first, second, third, fourth = experiment.source_refs
    if (
        first.section_label != "C13-A03"
        or first.printed_pages.start != 306
        or first.printed_pages.end != 309
        or second.section_label != "C13-A04"
        or second.printed_pages.start != 306
        or second.printed_pages.end != 309
        or third.section_label != "Chapter 13 section 2"
        or third.printed_pages.start != 306
        or third.printed_pages.end != 309
        or fourth.section_label != "Code 13.1.yaml"
        or fourth.printed_pages.start != 307
        or fourth.printed_pages.end != 308
        or fourth.code_ids != ("Code 13.1.yaml",)
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or fourth.source_revision != "V15"
        or first.unit_id != "Chapter_13"
        or second.unit_id != "Chapter_13"
        or third.unit_id != "Chapter_13"
        or fourth.unit_id != "Chapter_13"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or fourth.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
        or fourth.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "registry lineage attribution drifted")


def _require_dataset_snapshot(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "dataset snapshot descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_13":
        raise ContractViolation("OUTPUT_CONTRACT", "dataset snapshot must be Chapter 13 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != SNAPSHOT_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "dataset snapshot parameters drifted")
    if experiment.limits.product_parameter_keys != ("selector_length",):
        raise ContractViolation("INVALID_PARAMETER", "dataset snapshot cap drifted")
    if experiment.limits.max_parameter_product != 32:
        raise ContractViolation("INVALID_PARAMETER", "dataset snapshot cap drifted")
    if not any("C13-M03" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "dataset snapshot attribution drifted")
    if not any("Code 13.2.py" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "dataset snapshot attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "dataset snapshot supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "dataset snapshot attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C13-M03"
        or first.printed_pages.start != 310
        or first.printed_pages.end != 310
        or second.section_label != "C13-A07"
        or second.printed_pages.start != 310
        or second.printed_pages.end != 311
        or second.code_ids != ("Code 13.2.py",)
        or first.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_13"
        or second.unit_id != "Chapter_13"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "dataset snapshot attribution drifted")


def _require_retraining_review(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "retraining review descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_13":
        raise ContractViolation("OUTPUT_CONTRACT", "retraining review must be Chapter 13 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != RETRAIN_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "retraining review parameters drifted")
    if experiment.limits.product_parameter_keys != ("threshold_bps",):
        raise ContractViolation("INVALID_PARAMETER", "retraining review cap drifted")
    if experiment.limits.max_parameter_product != 10_000:
        raise ContractViolation("INVALID_PARAMETER", "retraining review cap drifted")
    if not any("C13-M04" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "retraining review attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "retraining review supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "retraining review attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C13-M04"
        or first.printed_pages.start != 313
        or first.printed_pages.end != 313
        or second.section_label != "Chapter 13 section 4"
        or second.printed_pages.start != 313
        or second.printed_pages.end != 313
        or first.code_ids != ()
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_13"
        or second.unit_id != "Chapter_13"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "retraining review attribution drifted")


def _require_release_acceptance(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "release acceptance descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_13":
        raise ContractViolation("OUTPUT_CONTRACT", "release acceptance must be Chapter 13 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != ACCEPTANCE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "release acceptance parameters drifted")
    if experiment.limits.product_parameter_keys != ("quality_bps",):
        raise ContractViolation("INVALID_PARAMETER", "release acceptance cap drifted")
    if experiment.limits.max_parameter_product != 10_000:
        raise ContractViolation("INVALID_PARAMETER", "release acceptance cap drifted")
    if not any("C13-M02" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "release acceptance attribution drifted")
    if not any("PC-306" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "release acceptance attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "release acceptance supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 4:
        raise ContractViolation("OUTPUT_CONTRACT", "release acceptance attribution drifted")
    first, second, third, fourth = experiment.source_refs
    if (
        first.section_label != "C13-M02"
        or first.printed_pages.start != 306
        or first.printed_pages.end != 306
        or second.section_label != "Figure 13.2"
        or second.printed_pages.start != 306
        or second.printed_pages.end != 306
        or third.section_label != "PC-306"
        or third.printed_pages.start != 306
        or third.printed_pages.end != 306
        or fourth.section_label != "Chapter 13 exercise"
        or fourth.printed_pages.start != 321
        or fourth.printed_pages.end != 321
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ()
        or fourth.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or fourth.source_revision != "V15"
        or first.unit_id != "Chapter_13"
        or second.unit_id != "Chapter_13"
        or third.unit_id != "Chapter_13"
        or fourth.unit_id != "Chapter_13"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or fourth.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
        or fourth.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "release acceptance attribution drifted")


def _require_canary_promotion(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "canary promotion descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_13":
        raise ContractViolation("OUTPUT_CONTRACT", "canary promotion must be Chapter 13 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != CANARY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "canary promotion parameters drifted")
    if experiment.limits.product_parameter_keys != ("evidence_count",):
        raise ContractViolation("INVALID_PARAMETER", "canary promotion cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "canary promotion cap drifted")
    if not any("C13-A05" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "canary promotion attribution drifted")
    if not any("Figure 13.6" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "canary promotion attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "canary promotion supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "canary promotion attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "C13-A05"
        or first.printed_pages.start != 309
        or first.printed_pages.end != 309
        or second.section_label != "C13-A10"
        or second.printed_pages.start != 317
        or second.printed_pages.end != 317
        or third.section_label != "Figure 13.6"
        or third.printed_pages.start != 317
        or third.printed_pages.end != 317
        or first.code_ids != ()
        or second.code_ids != ()
        or third.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_13"
        or second.unit_id != "Chapter_13"
        or third.unit_id != "Chapter_13"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "canary promotion attribution drifted")


def _require_feedback_coverage(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "feedback coverage descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_13":
        raise ContractViolation("OUTPUT_CONTRACT", "feedback coverage must be Chapter 13 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != FEEDBACK_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "feedback coverage parameters drifted")
    if experiment.limits.product_parameter_keys != ("count_total",):
        raise ContractViolation("INVALID_PARAMETER", "feedback coverage cap drifted")
    if experiment.limits.max_parameter_product != 40_000:
        raise ContractViolation("INVALID_PARAMETER", "feedback coverage cap drifted")
    if not any("C13-A12" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "feedback coverage attribution drifted")
    if not any("C13-A13" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "feedback coverage attribution drifted")
    if not any("Code 13.3.py" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "feedback coverage attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "feedback coverage supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "feedback coverage attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "C13-A12"
        or first.printed_pages.start != 320
        or first.printed_pages.end != 320
        or first.code_ids != ()
        or second.section_label != "Code 13.3.py"
        or second.printed_pages.start != 320
        or second.printed_pages.end != 320
        or second.code_ids != ("Code 13.3.py",)
        or third.section_label != "C13-A13"
        or third.printed_pages.start != 320
        or third.printed_pages.end != 320
        or third.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_13"
        or second.unit_id != "Chapter_13"
        or third.unit_id != "Chapter_13"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "feedback coverage attribution drifted")


def _require_synthetic_stream(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "synthetic stream descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_14":
        raise ContractViolation("OUTPUT_CONTRACT", "synthetic stream must be Chapter 14 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != STREAM_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "synthetic stream parameters drifted")
    if experiment.limits.product_parameter_keys != ("event_count",):
        raise ContractViolation("INVALID_PARAMETER", "synthetic stream cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "synthetic stream cap drifted")
    if not any("C14-M01" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "synthetic stream attribution drifted")
    if not any("Figure 14.4" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "synthetic stream attribution drifted")
    if not any("Code 14.1.py" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "synthetic stream attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "synthetic stream supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "synthetic stream attribution drifted")
    first, second, third = experiment.source_refs
    if (
        first.section_label != "C14-M01"
        or first.printed_pages.start != 331
        or first.printed_pages.end != 332
        or first.code_ids != ()
        or second.section_label != "Figure 14.4"
        or second.printed_pages.start != 336
        or second.printed_pages.end != 336
        or second.code_ids != ()
        or third.section_label != "C14-A08"
        or third.printed_pages.start != 341
        or third.printed_pages.end != 342
        or third.code_ids != ("Code 14.1.py",)
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or third.source_revision != "V15"
        or first.unit_id != "Chapter_14"
        or second.unit_id != "Chapter_14"
        or third.unit_id != "Chapter_14"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or third.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
        or third.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "synthetic stream attribution drifted")


def _require_windowed_throughput(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "windowed throughput descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_14":
        raise ContractViolation("OUTPUT_CONTRACT", "windowed throughput must be Chapter 14 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != THROUGHPUT_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "windowed throughput parameters drifted")
    if experiment.limits.product_parameter_keys != ("request_count",):
        raise ContractViolation("INVALID_PARAMETER", "windowed throughput cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "windowed throughput cap drifted")
    if not any("C14-M03" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "windowed throughput attribution drifted")
    if not any("half-open" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "windowed throughput attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "windowed throughput supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "windowed throughput attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C14-M03"
        or source.printed_pages.start != 337
        or source.printed_pages.end != 337
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_14"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "windowed throughput attribution drifted")


def _require_memory_domain(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "memory domain descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_14":
        raise ContractViolation("OUTPUT_CONTRACT", "memory domain must be Chapter 14 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != MEMORY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "memory domain parameters drifted")
    if experiment.limits.product_parameter_keys != ("kv_span_mib",):
        raise ContractViolation("INVALID_PARAMETER", "memory domain cap drifted")
    if experiment.limits.max_parameter_product != 1_000_000:
        raise ContractViolation("INVALID_PARAMETER", "memory domain cap drifted")
    if not any("C14-M04" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "memory domain attribution drifted")
    if not any("integer MiB" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "memory domain attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "memory domain supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "memory domain attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C14-M04"
        or source.printed_pages.start != 338
        or source.printed_pages.end != 338
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_14"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "memory domain attribution drifted")


def _require_continuous_batching(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "continuous batching descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_14":
        raise ContractViolation("OUTPUT_CONTRACT", "continuous batching must be Chapter 14 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != BATCH_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "continuous batching parameters drifted")
    if experiment.limits.product_parameter_keys != ("work_units",):
        raise ContractViolation("INVALID_PARAMETER", "continuous batching cap drifted")
    if experiment.limits.max_parameter_product != 32:
        raise ContractViolation("INVALID_PARAMETER", "continuous batching cap drifted")
    if not any("C14-A05" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "continuous batching attribution drifted")
    if not any("FIFO" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "continuous batching attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "continuous batching supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "continuous batching attribution drifted")
    first, second = experiment.source_refs
    if (
        first.section_label != "C14-A05"
        or first.printed_pages.start != 336
        or first.printed_pages.end != 338
        or first.code_ids != ()
        or second.section_label != "Chapter 14 section 4"
        or second.printed_pages.start != 336
        or second.printed_pages.end != 338
        or second.code_ids != ()
        or first.source_revision != "V15"
        or second.source_revision != "V15"
        or first.unit_id != "Chapter_14"
        or second.unit_id != "Chapter_14"
        or first.implementation_class != "supplementary"
        or second.implementation_class != "supplementary"
        or first.correction_ids != ()
        or second.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "continuous batching attribution drifted")


def _require_ticket_action(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "ticket action descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_15":
        raise ContractViolation("OUTPUT_CONTRACT", "ticket action must be Chapter 15 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != TICKET_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "ticket action parameters drifted")
    if experiment.limits.product_parameter_keys != ("proposal_count",):
        raise ContractViolation("INVALID_PARAMETER", "ticket action cap drifted")
    if experiment.limits.max_parameter_product != 1:
        raise ContractViolation("INVALID_PARAMETER", "ticket action cap drifted")
    if not any("C15-A07" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "ticket action attribution drifted")
    if not any("Code 15.1.py" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "ticket action attribution drifted")
    if not any("C15-A04" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "ticket action attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "ticket action supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "ticket action attribution drifted")
    schema, policy = experiment.source_refs
    if (
        schema.section_label != "C15-A07"
        or schema.printed_pages.start != 359
        or schema.printed_pages.end != 359
        or schema.code_ids != ("Code 15.1.py",)
        or policy.section_label != "C15-A04"
        or policy.printed_pages.start != 352
        or policy.printed_pages.end != 355
        or policy.code_ids != ()
        or schema.source_revision != "V15"
        or policy.source_revision != "V15"
        or schema.unit_id != "Chapter_15"
        or policy.unit_id != "Chapter_15"
        or schema.implementation_class != "supplementary"
        or policy.implementation_class != "supplementary"
        or schema.correction_ids != ()
        or policy.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "ticket action attribution drifted")


def _require_expected_risk(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "additive risk descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_15":
        raise ContractViolation("OUTPUT_CONTRACT", "additive risk must be Chapter 15 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != RISK_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "additive risk parameters drifted")
    if experiment.limits.product_parameter_keys != ("mode_count",):
        raise ContractViolation("INVALID_PARAMETER", "additive risk cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "additive risk cap drifted")
    if not any("C15-M01" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "additive risk attribution drifted")
    if not any("co-occur" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "additive risk attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "additive risk supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "additive risk attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C15-M01"
        or source.printed_pages.start != 352
        or source.printed_pages.end != 352
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_15"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "additive risk attribution drifted")


def _require_schema_violation(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "schema violation descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_15":
        raise ContractViolation("OUTPUT_CONTRACT", "schema violation must be Chapter 15 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != VIOLATION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "schema violation parameters drifted")
    if experiment.limits.product_parameter_keys != ("total_responses",):
        raise ContractViolation("INVALID_PARAMETER", "schema violation cap drifted")
    if experiment.limits.max_parameter_product != 10_000:
        raise ContractViolation("INVALID_PARAMETER", "schema violation cap drifted")
    if not any("C15-M02" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "schema violation attribution drifted")
    if not any("366" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "schema violation attribution drifted")
    if not any("both counts" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "schema violation attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "schema violation supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "schema violation attribution drifted")
    metric, exercise = experiment.source_refs
    if (
        metric.section_label != "C15-M02"
        or metric.printed_pages.start != 357
        or metric.printed_pages.end != 357
        or metric.code_ids != ()
        or exercise.section_label != "solved exercise"
        or exercise.printed_pages.start != 366
        or exercise.printed_pages.end != 366
        or exercise.code_ids != ()
        or metric.source_revision != "V15"
        or exercise.source_revision != "V15"
        or metric.unit_id != "Chapter_15"
        or exercise.unit_id != "Chapter_15"
        or metric.implementation_class != "supplementary"
        or exercise.implementation_class != "supplementary"
        or metric.correction_ids != ()
        or exercise.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "schema violation attribution drifted")


def _require_slice_error_rates(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "slice error descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_15":
        raise ContractViolation("OUTPUT_CONTRACT", "slice error must be Chapter 15 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != SLICE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "slice error parameters drifted")
    if experiment.limits.product_parameter_keys != ("slice_count",):
        raise ContractViolation("INVALID_PARAMETER", "slice error cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "slice error cap drifted")
    if not any("C15-A08" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "slice error attribution drifted")
    if not any("C15-A09" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "slice error attribution drifted")
    if not any("section 5" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "slice error attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "slice error supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "slice error attribution drifted")
    first, second, third = experiment.source_refs
    labels = (
        (first, "C15-A08"),
        (second, "C15-A09"),
        (third, "Chapter 15 section 5"),
    )
    if any(
        source.section_label != label
        or source.printed_pages.start != 361
        or source.printed_pages.end != 362
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_15"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
        for source, label in labels
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "slice error attribution drifted")


def _require_context_authority(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "context authority descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_15":
        raise ContractViolation("OUTPUT_CONTRACT", "context authority must be Chapter 15 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != AUTHORITY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "context authority parameters drifted")
    if experiment.limits.product_parameter_keys != ("entry_count",):
        raise ContractViolation("INVALID_PARAMETER", "context authority cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "context authority cap drifted")
    if not any("C15-A03" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "context authority attribution drifted")
    if not any("C15-A04" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "context authority attribution drifted")
    if not any("section 2" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "context authority attribution drifted")
    if not any("Figure 15.2" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "context authority attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "context authority supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 4:
        raise ContractViolation("OUTPUT_CONTRACT", "context authority attribution drifted")
    expected = (
        ("C15-A03", 352, 355),
        ("C15-A04", 352, 355),
        ("Chapter 15 section 2", 352, 355),
        ("Figure 15.2", 354, 354),
    )
    for source, (label, start, end) in zip(experiment.source_refs, expected, strict=True):
        if (
            source.section_label != label
            or source.printed_pages.start != start
            or source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_15"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "context authority attribution drifted")


def _require_stage_reliability(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "stage reliability descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_16":
        raise ContractViolation("OUTPUT_CONTRACT", "stage reliability must be Chapter 16 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != STAGE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "stage reliability parameters drifted")
    if experiment.limits.product_parameter_keys != ("stage_count",):
        raise ContractViolation("INVALID_PARAMETER", "stage reliability cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "stage reliability cap drifted")
    if not any("C16-M01" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "stage reliability attribution drifted")
    if not any("391" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "stage reliability attribution drifted")
    if not any("independent" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "stage reliability attribution drifted")
    if not any("no recovery" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "stage reliability attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "stage reliability supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "stage reliability attribution drifted")
    metric, exercise = experiment.source_refs
    if (
        metric.section_label != "C16-M01"
        or metric.printed_pages.start != 373
        or metric.printed_pages.end != 373
        or metric.code_ids != ()
        or exercise.section_label != "solved exercise"
        or exercise.printed_pages.start != 391
        or exercise.printed_pages.end != 391
        or exercise.code_ids != ()
        or metric.source_revision != "V15"
        or exercise.source_revision != "V15"
        or metric.unit_id != "Chapter_16"
        or exercise.unit_id != "Chapter_16"
        or metric.implementation_class != "supplementary"
        or exercise.implementation_class != "supplementary"
        or metric.correction_ids != ()
        or exercise.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "stage reliability attribution drifted")


def _require_policy_selection(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "policy selection descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_16":
        raise ContractViolation("OUTPUT_CONTRACT", "policy selection must be Chapter 16 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != SELECTION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "policy selection parameters drifted")
    if experiment.limits.product_parameter_keys != ("candidate_count",):
        raise ContractViolation("INVALID_PARAMETER", "policy selection cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "policy selection cap drifted")
    if not any("C16-M02" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "policy selection attribution drifted")
    if not any("declaration-order" in assumption for assumption in experiment.assumptions):
        raise ContractViolation("OUTPUT_CONTRACT", "policy selection attribution drifted")
    if not any("supplementary" in assumption for assumption in experiment.assumptions):
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "policy selection supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "policy selection attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C16-M02"
        or source.printed_pages.start != 374
        or source.printed_pages.end != 374
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_16"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "policy selection attribution drifted")


def _require_bounded_workflow(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "workflow simulation descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_16":
        raise ContractViolation("OUTPUT_CONTRACT", "workflow simulation must be Chapter 16 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != WORKFLOW_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "workflow simulation parameters drifted")
    if experiment.limits.product_parameter_keys != ("stage_count",):
        raise ContractViolation("INVALID_PARAMETER", "workflow simulation cap drifted")
    if experiment.limits.max_parameter_product != 4:
        raise ContractViolation("INVALID_PARAMETER", "workflow simulation cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C16-A03" not in assumptions or "Code 16.1.py" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "workflow simulation attribution drifted")
    if "logical clock" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "workflow simulation supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "workflow simulation attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C16-A03"
        or source.printed_pages.start != 376
        or source.printed_pages.end != 377
        or source.code_ids != ("Code 16.1.py",)
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_16"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "workflow simulation attribution drifted")


def _require_staged_etl(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "staged ETL descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_16":
        raise ContractViolation("OUTPUT_CONTRACT", "staged ETL must be Chapter 16 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != ETL_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "staged ETL parameters drifted")
    if experiment.limits.product_parameter_keys != ("source_count",):
        raise ContractViolation("INVALID_PARAMETER", "staged ETL cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "staged ETL cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C16-A09" not in assumptions or "C16-A10" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "staged ETL attribution drifted")
    if "Code 16.4.py" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "staged ETL supplementary attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "staged ETL attribution drifted")
    labels = tuple(source.section_label for source in experiment.source_refs)
    if labels != ("C16-A09", "C16-A10"):
        raise ContractViolation("OUTPUT_CONTRACT", "staged ETL attribution drifted")
    first, second = experiment.source_refs
    if first.code_ids != ("Code 16.4.py",) or second.code_ids != ():
        raise ContractViolation("OUTPUT_CONTRACT", "staged ETL attribution drifted")
    for source in experiment.source_refs:
        if (
            source.printed_pages.start != 385
            or source.printed_pages.end != 386
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_16"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "staged ETL attribution drifted")


def _require_composite_score(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "composite score descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_16":
        raise ContractViolation("OUTPUT_CONTRACT", "composite score must be Chapter 16 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != COMPOSITE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "composite score parameters drifted")
    if experiment.limits.product_parameter_keys != ("component_count",):
        raise ContractViolation("INVALID_PARAMETER", "composite score cap drifted")
    if experiment.limits.max_parameter_product != 6:
        raise ContractViolation("INVALID_PARAMETER", "composite score cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C16-M11" not in assumptions or "390" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "composite score attribution drifted")
    if "gate-reason" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "composite score supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "composite score attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C16-M11"
        or source.printed_pages.start != 390
        or source.printed_pages.end != 390
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_16"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "composite score attribution drifted")


def _require_plan_adherence(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "plan adherence descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_17":
        raise ContractViolation("OUTPUT_CONTRACT", "plan adherence must be Chapter 17 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != ADHERENCE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "plan adherence parameters drifted")
    if experiment.limits.product_parameter_keys != ("step_count",):
        raise ContractViolation("INVALID_PARAMETER", "plan adherence cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "plan adherence cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C17-M01" not in assumptions or "402" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "plan adherence attribution drifted")
    if "supplementary" not in assumptions or "checkpoint bookkeeping" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "plan adherence supplementary attribution drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "plan adherence attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "C17-M01"
        or source.printed_pages.start != 402
        or source.printed_pages.end != 402
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Chapter_17"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "plan adherence attribution drifted")


def _require_ranking_metrics(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "ranking metrics descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_17":
        raise ContractViolation("OUTPUT_CONTRACT", "ranking metrics must be Chapter 17 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != RETRIEVAL_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "ranking metrics parameters drifted")
    if experiment.limits.product_parameter_keys != ("query_count",):
        raise ContractViolation("INVALID_PARAMETER", "ranking metrics cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "ranking metrics cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C17-M02" not in assumptions or "406" not in assumptions or "414" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "ranking metrics attribution drifted")
    if "empty-relevance" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "ranking metrics supplementary attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "ranking metrics attribution drifted")
    metric, exercise = experiment.source_refs
    if metric.section_label != "C17-M02" or exercise.section_label != "solved exercise":
        raise ContractViolation("OUTPUT_CONTRACT", "ranking metrics attribution drifted")
    if metric.printed_pages.start != 406 or exercise.printed_pages.start != 414:
        raise ContractViolation("OUTPUT_CONTRACT", "ranking metrics attribution drifted")
    for source, end in ((metric, 406), (exercise, 414)):
        if (
            source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_17"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "ranking metrics attribution drifted")


def _require_run_consistency(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "run consistency descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_17":
        raise ContractViolation("OUTPUT_CONTRACT", "run consistency must be Chapter 17 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != CONSISTENCY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "run consistency parameters drifted")
    if experiment.limits.product_parameter_keys != ("run_count",):
        raise ContractViolation("INVALID_PARAMETER", "run consistency cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "run consistency cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C17-M03" not in assumptions or "408" not in assumptions or "415" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "run consistency attribution drifted")
    if "canonical pair order" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "run consistency supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "run consistency attribution drifted")
    metric, exercise = experiment.source_refs
    if metric.section_label != "C17-M03" or exercise.section_label != "solved exercise":
        raise ContractViolation("OUTPUT_CONTRACT", "run consistency attribution drifted")
    if metric.printed_pages.start != 408 or exercise.printed_pages.start != 415:
        raise ContractViolation("OUTPUT_CONTRACT", "run consistency attribution drifted")
    for source, end in ((metric, 408), (exercise, 415)):
        if (
            source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_17"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "run consistency attribution drifted")


def _require_episode_success(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "episode success descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_17":
        raise ContractViolation("OUTPUT_CONTRACT", "episode success must be Chapter 17 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != EPISODE_SUCCESS_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "episode success parameters drifted")
    if experiment.limits.product_parameter_keys != ("episode_count",):
        raise ContractViolation("INVALID_PARAMETER", "episode success cap drifted")
    if experiment.limits.max_parameter_product != 64:
        raise ContractViolation("INVALID_PARAMETER", "episode success cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C17-M07" not in assumptions or "414" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "episode success attribution drifted")
    if "empty-batch" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "episode success supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "episode success attribution drifted")
    metric, exercise = experiment.source_refs
    if metric.section_label != "C17-M07" or exercise.section_label != "solved exercise":
        raise ContractViolation("OUTPUT_CONTRACT", "episode success attribution drifted")
    if metric.printed_pages.start != 414 or exercise.printed_pages.start != 414:
        raise ContractViolation("OUTPUT_CONTRACT", "episode success attribution drifted")
    for source in (metric, exercise):
        if (
            source.printed_pages.end != 414
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_17"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "episode success attribution drifted")


def _require_penalized_score(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "penalized score descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_17":
        raise ContractViolation("OUTPUT_CONTRACT", "penalized score must be Chapter 17 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != PENALIZED_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "penalized score parameters drifted")
    if experiment.limits.product_parameter_keys != ("component_count",):
        raise ContractViolation("INVALID_PARAMETER", "penalized score cap drifted")
    if experiment.limits.max_parameter_product != 6:
        raise ContractViolation("INVALID_PARAMETER", "penalized score cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C17-A08" not in assumptions or "Code 17.1.py" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "penalized score attribution drifted")
    if "C17-M06" not in assumptions or "411" not in assumptions or "413" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "penalized score attribution drifted")
    if "mandatory-constraint" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "penalized score supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "penalized score attribution drifted")
    listing, metric = experiment.source_refs
    if listing.section_label != "C17-A08" or metric.section_label != "C17-M06":
        raise ContractViolation("OUTPUT_CONTRACT", "penalized score attribution drifted")
    if listing.printed_pages.start != 411 or metric.printed_pages.start != 412:
        raise ContractViolation("OUTPUT_CONTRACT", "penalized score attribution drifted")
    if listing.code_ids != ("Code 17.1.py",) or metric.code_ids != ():
        raise ContractViolation("OUTPUT_CONTRACT", "penalized score attribution drifted")
    for source, end in ((listing, 412), (metric, 413)):
        if (
            source.printed_pages.end != end
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_17"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "penalized score attribution drifted")


def _require_utility_per_joule(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "utility per joule descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_18":
        raise ContractViolation("OUTPUT_CONTRACT", "utility per joule must be Chapter 18 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != UTILITY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "utility per joule parameters drifted")
    if experiment.limits.product_parameter_keys != ("dimension_count",):
        raise ContractViolation("INVALID_PARAMETER", "utility per joule cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "utility per joule cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C18-M01" not in assumptions or "419" not in assumptions or "422" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "utility per joule attribution drifted")
    if "436" not in assumptions or "437" not in assumptions or "solved exercise" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "utility per joule attribution drifted")
    if "zero-energy" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "utility per joule supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "utility per joule attribution drifted")
    metric, exercise = experiment.source_refs
    if metric.section_label != "C18-M01" or exercise.section_label != "solved exercise":
        raise ContractViolation("OUTPUT_CONTRACT", "utility per joule attribution drifted")
    if metric.printed_pages.start != 419 or exercise.printed_pages.start != 436:
        raise ContractViolation("OUTPUT_CONTRACT", "utility per joule attribution drifted")
    for source, end in ((metric, 422), (exercise, 437)):
        if (
            source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_18"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "utility per joule attribution drifted")


def _require_route_selection(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "route selection descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_18":
        raise ContractViolation("OUTPUT_CONTRACT", "route selection must be Chapter 18 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != ROUTE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "route selection parameters drifted")
    if experiment.limits.product_parameter_keys != ("candidate_count",):
        raise ContractViolation("INVALID_PARAMETER", "route selection cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "route selection cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C18-M02" not in assumptions or "421" not in assumptions or "423" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "route selection attribution drifted")
    if "C18-M04" not in assumptions or "437" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "route selection attribution drifted")
    if "declaration-order" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "route selection supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "route selection attribution drifted")
    metric, thermal, example = experiment.source_refs
    if metric.section_label != "C18-M02" or thermal.section_label != "C18-M04":
        raise ContractViolation("OUTPUT_CONTRACT", "route selection attribution drifted")
    if example.section_label != "worked routing example":
        raise ContractViolation("OUTPUT_CONTRACT", "route selection attribution drifted")
    expected = ((metric, 421, 421), (thermal, 423, 423), (example, 437, 437))
    for source, start, end in expected:
        if (
            source.printed_pages.start != start
            or source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_18"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "route selection attribution drifted")


def _require_proposal_validation(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "proposal validation descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_18":
        raise ContractViolation("OUTPUT_CONTRACT", "proposal validation must be Chapter 18 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != VALIDATION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "proposal validation parameters drifted")
    if experiment.limits.product_parameter_keys != ("proposal_count",):
        raise ContractViolation("INVALID_PARAMETER", "proposal validation cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "proposal validation cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C18-M05" not in assumptions or "Figure 18.3" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "proposal validation attribution drifted")
    if "C18-A03" not in assumptions or "Code 18.2.py" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "proposal validation attribution drifted")
    if "425" not in assumptions or "427" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "proposal validation attribution drifted")
    if "exhaustion" not in assumptions:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "proposal validation supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "proposal validation attribution drifted")
    metric, listing = experiment.source_refs
    if metric.section_label != "C18-M05" or listing.section_label != "C18-A03":
        raise ContractViolation("OUTPUT_CONTRACT", "proposal validation attribution drifted")
    if metric.printed_pages.start != 425 or listing.printed_pages.start != 427:
        raise ContractViolation("OUTPUT_CONTRACT", "proposal validation attribution drifted")
    if listing.code_ids != ("Code 18.2.py",) or metric.code_ids != ():
        raise ContractViolation("OUTPUT_CONTRACT", "proposal validation attribution drifted")
    for source, end in ((metric, 427), (listing, 427)):
        if (
            source.printed_pages.end != end
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_18"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "proposal validation attribution drifted")


def _require_team_latency(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "team latency descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_18":
        raise ContractViolation("OUTPUT_CONTRACT", "team latency must be Chapter 18 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != PROXY_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "team latency parameters drifted")
    if experiment.limits.product_parameter_keys != ("agent_count",):
        raise ContractViolation("INVALID_PARAMETER", "team latency cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "team latency cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C18-M06" not in assumptions or "428" not in assumptions or "437" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "team latency attribution drifted")
    if "solved exercise" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "team latency attribution drifted")
    if "overlapping" not in assumptions or "serialized" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "team latency accounting attribution drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "team latency attribution drifted")
    metric, exercise = experiment.source_refs
    if metric.section_label != "C18-M06" or exercise.section_label != "solved exercise":
        raise ContractViolation("OUTPUT_CONTRACT", "team latency attribution drifted")
    if metric.printed_pages.start != 428 or exercise.printed_pages.start != 437:
        raise ContractViolation("OUTPUT_CONTRACT", "team latency attribution drifted")
    for source, end in ((metric, 428), (exercise, 437)):
        if (
            source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_18"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "team latency attribution drifted")


def _require_hardware_tradeoff(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "hardware tradeoff descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Chapter_18":
        raise ContractViolation("OUTPUT_CONTRACT", "hardware tradeoff must be Chapter 18 mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != HARDWARE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "hardware tradeoff parameters drifted")
    if experiment.limits.product_parameter_keys != ("design_count",):
        raise ContractViolation("INVALID_PARAMETER", "hardware tradeoff cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "hardware tradeoff cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "C18-M07" not in assumptions or "431" not in assumptions or "437" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "hardware tradeoff attribution drifted")
    if "solved exercise" not in assumptions or "Pareto" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "hardware tradeoff attribution drifted")
    if "supplementary" not in assumptions:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "hardware tradeoff supplementary attribution drifted",
        )
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "hardware tradeoff attribution drifted")
    metric, exercise = experiment.source_refs
    if metric.section_label != "C18-M07" or exercise.section_label != "solved exercise":
        raise ContractViolation("OUTPUT_CONTRACT", "hardware tradeoff attribution drifted")
    if metric.printed_pages.start != 431 or exercise.printed_pages.start != 437:
        raise ContractViolation("OUTPUT_CONTRACT", "hardware tradeoff attribution drifted")
    for source, end in ((metric, 431), (exercise, 437)):
        if (
            source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Chapter_18"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "hardware tradeoff attribution drifted")


def _require_finite_mapping(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_A":
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping must be Appendix A mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != MAPPING_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "finite mapping parameters drifted")
    if experiment.limits.product_parameter_keys != ("domain_count",):
        raise ContractViolation("INVALID_PARAMETER", "finite mapping cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "finite mapping cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AA-M05" not in assumptions or "AA-M06" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping attribution drifted")
    if "447" not in assumptions or "452" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping attribution drifted")
    if "448" not in assumptions or "451" not in assumptions or "Figure" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping attribution drifted")
    if "Appendix A" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping supplementary attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping attribution drifted")
    metric, companion, figures = experiment.source_refs
    if metric.section_label != "AA-M05" or companion.section_label != "AA-M06":
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping attribution drifted")
    if figures.section_label != "Figures A.2-A.5":
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping attribution drifted")
    if metric.printed_pages.start != 447 or companion.printed_pages.start != 447:
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping attribution drifted")
    if figures.printed_pages.start != 448 or figures.printed_pages.end != 451:
        raise ContractViolation("OUTPUT_CONTRACT", "finite mapping attribution drifted")
    for source in (metric, companion):
        if source.printed_pages.end != 452:
            raise ContractViolation("OUTPUT_CONTRACT", "finite mapping attribution drifted")
    for source in (metric, companion, figures):
        if (
            source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_A"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "finite mapping attribution drifted")


def _require_finite_sets(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "finite set descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_A":
        raise ContractViolation("OUTPUT_CONTRACT", "finite sets must be Appendix A mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != SETS_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "finite set parameters drifted")
    if experiment.limits.product_parameter_keys != ("universe_count",):
        raise ContractViolation("INVALID_PARAMETER", "finite set cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "finite set cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AA-M02" not in assumptions or "AA-M03" not in assumptions or "AA-M04" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "finite set attribution drifted")
    if "443" not in assumptions or "447" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "finite set attribution drifted")
    if "Appendix A" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "finite set supplementary attribution drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "finite set attribution drifted")
    first, second, third = experiment.source_refs
    labels = (first.section_label, second.section_label, third.section_label)
    if labels != ("AA-M02", "AA-M03", "AA-M04"):
        raise ContractViolation("OUTPUT_CONTRACT", "finite set attribution drifted")
    for source in (first, second, third):
        if (
            source.printed_pages.start != 443
            or source.printed_pages.end != 447
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_A"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "finite set attribution drifted")


def _require_vector_distance(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "vector distance descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_A":
        raise ContractViolation("OUTPUT_CONTRACT", "vector distance must be Appendix A mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != VECTOR_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "vector distance parameters drifted")
    if experiment.limits.product_parameter_keys != ("dimension",):
        raise ContractViolation("INVALID_PARAMETER", "vector distance cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "vector distance cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AA-M09" not in assumptions or "AA-M10" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "vector distance attribution drifted")
    if "452" not in assumptions or "455" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "vector distance attribution drifted")
    if "Appendix A" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "vector distance supplementary attribution drifted")
    if "1e-12" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "vector distance tolerance drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "vector distance attribution drifted")
    first, second = experiment.source_refs
    if first.section_label != "AA-M09" or second.section_label != "AA-M10":
        raise ContractViolation("OUTPUT_CONTRACT", "vector distance attribution drifted")
    for source in (first, second):
        if (
            source.printed_pages.start != 452
            or source.printed_pages.end != 455
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_A"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "vector distance attribution drifted")


def _require_planar_rotation(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "planar rotation descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_A":
        raise ContractViolation("OUTPUT_CONTRACT", "planar rotation must be Appendix A mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != ROTATION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "planar rotation parameters drifted")
    if experiment.limits.product_parameter_keys != ("coordinate_count",):
        raise ContractViolation("INVALID_PARAMETER", "planar rotation cap drifted")
    if experiment.limits.max_parameter_product != 2:
        raise ContractViolation("INVALID_PARAMETER", "planar rotation cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AA-M12" not in assumptions or "AA-M13" not in assumptions or "AA-M14" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "planar rotation attribution drifted")
    if "455" not in assumptions or "461" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "planar rotation attribution drifted")
    if "463" not in assumptions or "464" not in assumptions or "solved exercise" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "planar rotation attribution drifted")
    if "Appendix A" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "planar rotation supplementary attribution drifted")
    if "1e-12" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "planar rotation tolerance drifted")
    if len(experiment.source_refs) != 4:
        raise ContractViolation("OUTPUT_CONTRACT", "planar rotation attribution drifted")
    first, second, third, exercise = experiment.source_refs
    labels = (first.section_label, second.section_label, third.section_label, exercise.section_label)
    if labels != ("AA-M12", "AA-M13", "AA-M14", "solved exercise 7"):
        raise ContractViolation("OUTPUT_CONTRACT", "planar rotation attribution drifted")
    for source in (first, second, third):
        if source.printed_pages.start != 455 or source.printed_pages.end != 461:
            raise ContractViolation("OUTPUT_CONTRACT", "planar rotation attribution drifted")
    if exercise.printed_pages.start != 463 or exercise.printed_pages.end != 464:
        raise ContractViolation("OUTPUT_CONTRACT", "planar rotation attribution drifted")
    for source in (first, second, third, exercise):
        if (
            source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_A"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "planar rotation attribution drifted")


def _require_indexed_aggregation(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "indexed aggregation descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_A":
        raise ContractViolation("OUTPUT_CONTRACT", "indexed aggregation must be Appendix A mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != AGGREGATION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "indexed aggregation parameters drifted")
    if experiment.limits.product_parameter_keys != ("value_count",):
        raise ContractViolation("INVALID_PARAMETER", "indexed aggregation cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "indexed aggregation cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AA-M07" not in assumptions or "AA-M08" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "indexed aggregation attribution drifted")
    if "452" not in assumptions or "454" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "indexed aggregation attribution drifted")
    if "Appendix A" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation(
            "OUTPUT_CONTRACT",
            "indexed aggregation supplementary attribution drifted",
        )
    if "zero-based" not in assumptions or "tie" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "indexed aggregation convention drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "indexed aggregation attribution drifted")
    first, second = experiment.source_refs
    if first.section_label != "AA-M07" or second.section_label != "AA-M08":
        raise ContractViolation("OUTPUT_CONTRACT", "indexed aggregation attribution drifted")
    for source in (first, second):
        if (
            source.printed_pages.start != 452
            or source.printed_pages.end != 454
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_A"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "indexed aggregation attribution drifted")


def _require_rectangular_product(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "rectangular product descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_B":
        raise ContractViolation("OUTPUT_CONTRACT", "rectangular product must be Appendix B mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != PRODUCT_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "rectangular product parameters drifted")
    if experiment.limits.product_parameter_keys != ("left_rows", "left_cols", "right_cols"):
        raise ContractViolation("INVALID_PARAMETER", "rectangular product cap drifted")
    if experiment.limits.max_parameter_product != 64:
        raise ContractViolation("INVALID_PARAMETER", "rectangular product cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AB-M10" not in assumptions or "483" not in assumptions or "489" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "rectangular product attribution drifted")
    if "Figure B.1" not in assumptions or "484" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "rectangular product figure drifted")
    if "AB-E01" not in assumptions or "490" not in assumptions or "491" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "rectangular product example drifted")
    if "Appendix B" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "rectangular product supplementary drifted")
    if "operation-count" not in assumptions or "evidence ordering" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "rectangular product convention drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "rectangular product attribution drifted")
    rule, figure, example = experiment.source_refs
    if rule.section_label != "AB-M10" or figure.section_label != "Figure B.1":
        raise ContractViolation("OUTPUT_CONTRACT", "rectangular product attribution drifted")
    if example.section_label != "AB-E01":
        raise ContractViolation("OUTPUT_CONTRACT", "rectangular product attribution drifted")
    expected = (
        (rule, 483, 489),
        (figure, 484, 484),
        (example, 490, 491),
    )
    for source, start, end in expected:
        if (
            source.printed_pages.start != start
            or source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_B"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "rectangular product attribution drifted")


def _require_linear_map(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "linear map descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_B":
        raise ContractViolation("OUTPUT_CONTRACT", "linear map must be Appendix B mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != LINEAR_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "linear map parameters drifted")
    if experiment.limits.product_parameter_keys != ("input_rows", "input_cols", "weight_cols"):
        raise ContractViolation("INVALID_PARAMETER", "linear map cap drifted")
    if experiment.limits.max_parameter_product != 64:
        raise ContractViolation("INVALID_PARAMETER", "linear map cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AB-M03" not in assumptions or "473" not in assumptions or "476" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "linear map attribution drifted")
    if "474" not in assumptions or "matrix example" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "linear map example drifted")
    if "AB-M06" not in assumptions or "477" not in assumptions or "479" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "linear map attribution drifted")
    if "AB-E02" not in assumptions or "Appendix B" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "linear map fixture drifted")
    if "supplementary" not in assumptions or "finite bounds" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "linear map supplementary drifted")
    if "evidence ordering" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "linear map evidence convention drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "linear map attribution drifted")
    first, second = experiment.source_refs
    if first.section_label != "AB-M03" or second.section_label != "AB-M06":
        raise ContractViolation("OUTPUT_CONTRACT", "linear map attribution drifted")
    expected = ((first, 473, 476), (second, 477, 479))
    for source, start, end in expected:
        if (
            source.printed_pages.start != start
            or source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_B"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "linear map attribution drifted")


def _require_image_kernel(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "image kernel descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_B":
        raise ContractViolation("OUTPUT_CONTRACT", "image kernel must be Appendix B mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != IMAGE_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "image kernel parameters drifted")
    if experiment.limits.product_parameter_keys != ("weight_rows", "weight_cols"):
        raise ContractViolation("INVALID_PARAMETER", "image kernel cap drifted")
    if experiment.limits.max_parameter_product != 16:
        raise ContractViolation("INVALID_PARAMETER", "image kernel cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AB-M03" not in assumptions or "AB-M04" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "image kernel attribution drifted")
    if "473" not in assumptions or "476" not in assumptions or "474" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "image kernel attribution drifted")
    if "matrix example" not in assumptions or "Appendix B" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "image kernel example drifted")
    if "rational" not in assumptions or "basis convention" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "image kernel convention drifted")
    if "finite bounds" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "image kernel supplementary drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "image kernel attribution drifted")
    first, second = experiment.source_refs
    if first.section_label != "AB-M03" or second.section_label != "AB-M04":
        raise ContractViolation("OUTPUT_CONTRACT", "image kernel attribution drifted")
    for source in (first, second):
        if (
            source.printed_pages.start != 473
            or source.printed_pages.end != 476
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_B"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "image kernel attribution drifted")


def _require_vector_projection(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "vector projection descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_B":
        raise ContractViolation("OUTPUT_CONTRACT", "vector projection must be Appendix B mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != PROJECTION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "vector projection parameters drifted")
    if experiment.limits.product_parameter_keys != ("dimension",):
        raise ContractViolation("INVALID_PARAMETER", "vector projection cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "vector projection cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AB-M07" not in assumptions or "AB-M08" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "vector projection attribution drifted")
    if "479" not in assumptions or "482" not in assumptions or "Appendix B" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "vector projection attribution drifted")
    if "section 4" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "vector projection attribution drifted")
    if "rational" not in assumptions or "residual" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "vector projection convention drifted")
    if "1e-12" not in assumptions or "finite" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "vector projection tolerance drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "vector projection attribution drifted")
    first, second = experiment.source_refs
    if first.section_label != "AB-M07" or second.section_label != "AB-M08":
        raise ContractViolation("OUTPUT_CONTRACT", "vector projection attribution drifted")
    for source in (first, second):
        if (
            source.printed_pages.start != 479
            or source.printed_pages.end != 482
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_B"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "vector projection attribution drifted")


def _require_qkv_ledger(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_B":
        raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger must be Appendix B mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != LEDGER_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "QKV ledger parameters drifted")
    if experiment.limits.product_parameter_keys != (
        "input_rows",
        "input_cols",
        "query_cols",
        "key_cols",
        "value_cols",
    ):
        raise ContractViolation("INVALID_PARAMETER", "QKV ledger cap drifted")
    if experiment.limits.max_parameter_product != 1024:
        raise ContractViolation("INVALID_PARAMETER", "QKV ledger cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AB-A01" not in assumptions or "486" not in assumptions or "489" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger attribution drifted")
    if "Figure B.2" not in assumptions or "488" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger figure drifted")
    if "AB-M11" not in assumptions or "Appendix B" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger attribution drifted")
    if "finite bounds" not in assumptions or "reporting order" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger convention drifted")
    if "exact integer" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger supplementary drifted")
    if len(experiment.source_refs) != 3:
        raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger attribution drifted")
    rule, figure, section = experiment.source_refs
    if rule.section_label != "AB-A01" or figure.section_label != "Figure B.2":
        raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger attribution drifted")
    if section.section_label != "AB-M11":
        raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger attribution drifted")
    expected = ((rule, 486, 489), (figure, 488, 488), (section, 489, 489))
    for source, start, end in expected:
        if (
            source.printed_pages.start != start
            or source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_B"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "QKV ledger attribution drifted")


def _require_categorical_mass(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "categorical mass descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_C":
        raise ContractViolation("OUTPUT_CONTRACT", "categorical mass must be Appendix C mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != CATEGORICAL_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "categorical mass parameters drifted")
    if experiment.limits.product_parameter_keys != ("vocabulary_count",):
        raise ContractViolation("INVALID_PARAMETER", "categorical mass cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "categorical mass cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AC-M02" not in assumptions or "500" not in assumptions or "502" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "categorical mass attribution drifted")
    if "Figure C.1" not in assumptions or "Appendix C" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "categorical mass figure drifted")
    if "section 1" not in assumptions or "basis-point" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "categorical mass convention drifted")
    if "event aggregation" not in assumptions or "evidence ordering" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "categorical mass convention drifted")
    if "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "categorical mass supplementary drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "categorical mass attribution drifted")
    section, figure = experiment.source_refs
    if section.section_label != "AC-M02" or figure.section_label != "Figure C.1":
        raise ContractViolation("OUTPUT_CONTRACT", "categorical mass attribution drifted")
    expected = ((section, 500, 502), (figure, 502, 502))
    for source, start, end in expected:
        if (
            source.printed_pages.start != start
            or source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_C"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "categorical mass attribution drifted")


def _require_joint_mass(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "joint mass descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_C":
        raise ContractViolation("OUTPUT_CONTRACT", "joint mass must be Appendix C mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != JOINT_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "joint mass parameters drifted")
    if experiment.limits.product_parameter_keys != ("x_count", "y_count"):
        raise ContractViolation("INVALID_PARAMETER", "joint mass cap drifted")
    if experiment.limits.max_parameter_product != 64:
        raise ContractViolation("INVALID_PARAMETER", "joint mass cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AC-M03" not in assumptions or "AC-M05" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "joint mass attribution drifted")
    if "502" not in assumptions or "505" not in assumptions or "Appendix C" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "joint mass attribution drifted")
    if "section 2" not in assumptions or "basis-point" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "joint mass convention drifted")
    if "exact rational" not in assumptions or "zero-marginal" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "joint mass convention drifted")
    if "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "joint mass supplementary drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "joint mass attribution drifted")
    first, second = experiment.source_refs
    if first.section_label != "AC-M03" or second.section_label != "AC-M05":
        raise ContractViolation("OUTPUT_CONTRACT", "joint mass attribution drifted")
    expected = ((first, 502, 505), (second, 502, 505))
    for source, start, end in expected:
        if (
            source.printed_pages.start != start
            or source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_C"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "joint mass attribution drifted")


def _require_population_moments(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "population moments descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_C":
        raise ContractViolation("OUTPUT_CONTRACT", "population moments must be Appendix C mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != MOMENTS_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "population moments parameters drifted")
    if experiment.limits.product_parameter_keys != ("observation_count",):
        raise ContractViolation("INVALID_PARAMETER", "population moments cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "population moments cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AC-M06" not in assumptions or "AC-M07" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "population moments attribution drifted")
    if "505" not in assumptions or "506" not in assumptions or "Appendix C" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "population moments attribution drifted")
    if "section 3" not in assumptions or "finite input caps" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "population moments convention drifted")
    if "basis-point" not in assumptions or "reduced rational" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "population moments convention drifted")
    if "side-by-side" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "population moments supplementary drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "population moments attribution drifted")
    first, second = experiment.source_refs
    if first.section_label != "AC-M06" or second.section_label != "AC-M07":
        raise ContractViolation("OUTPUT_CONTRACT", "population moments attribution drifted")
    expected = ((first, 505, 506), (second, 505, 506))
    for source, start, end in expected:
        if (
            source.printed_pages.start != start
            or source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_C"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "population moments attribution drifted")


def _require_information_measures(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "information measures descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_C":
        raise ContractViolation("OUTPUT_CONTRACT", "information measures must be Appendix C mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != INFORMATION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "information measures parameters drifted")
    if experiment.limits.product_parameter_keys != ("vocabulary_count",):
        raise ContractViolation("INVALID_PARAMETER", "information measures cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "information measures cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AC-M08" not in assumptions or "AC-M09" not in assumptions or "AC-M11" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "information measures attribution drifted")
    if "506" not in assumptions or "507" not in assumptions or "510" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "information measures attribution drifted")
    if "Appendix C" not in assumptions or "section 4" not in assumptions or "section 5" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "information measures attribution drifted")
    if "Figure C.4" not in assumptions or "Figure C.5" not in assumptions or "508" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "information measures figure drifted")
    if "basis-point" not in assumptions or "reporting order" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "information measures convention drifted")
    if "positive-infinity" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "information measures supplementary drifted")
    if len(experiment.source_refs) != 4:
        raise ContractViolation("OUTPUT_CONTRACT", "information measures attribution drifted")
    section, span, figure_4, figure_5 = experiment.source_refs
    labels = (
        (section, "AC-M08", 506, 507),
        (span, "AC-M09-AC-M11", 507, 510),
        (figure_4, "Figure C.4", 508, 508),
        (figure_5, "Figure C.5", 510, 510),
    )
    for source, label, start, end in labels:
        if (
            source.section_label != label
            or source.printed_pages.start != start
            or source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_C"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "information measures attribution drifted")


def _require_temperature_softmax(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_C":
        raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax must be Appendix C mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != SOFTMAX_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "temperature softmax parameters drifted")
    if experiment.limits.product_parameter_keys != ("vocabulary_count",):
        raise ContractViolation("INVALID_PARAMETER", "temperature softmax cap drifted")
    if experiment.limits.max_parameter_product != 8:
        raise ContractViolation("INVALID_PARAMETER", "temperature softmax cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AC-M12" not in assumptions or "AC-M14" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax attribution drifted")
    if "510" not in assumptions or "512" not in assumptions or "Appendix C" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax attribution drifted")
    if "section 6" not in assumptions or "section 7" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax attribution drifted")
    if "Figure C.6" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax figure drifted")
    if "input caps" not in assumptions or "thousandth-unit" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax convention drifted")
    if "binary64 underflow" not in assumptions or "first-declared" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax convention drifted")
    if "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax supplementary drifted")
    if len(experiment.source_refs) != 2:
        raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax attribution drifted")
    section, figure = experiment.source_refs
    expected = ((section, "AC-M12-AC-M14", 510, 512), (figure, "Figure C.6", 512, 512))
    for source, label, start, end in expected:
        if (
            source.section_label != label
            or source.printed_pages.start != start
            or source.printed_pages.end != end
            or source.code_ids != ()
            or source.source_revision != "V15"
            or source.unit_id != "Appendix_C"
            or source.implementation_class != "supplementary"
            or source.correction_ids != ()
        ):
            raise ContractViolation("OUTPUT_CONTRACT", "temperature softmax attribution drifted")


def _require_sequence_factorization(experiment: ExperimentDescriptor) -> None:
    if experiment.experiment_version != "0.1.0" or experiment.availability != "available":
        raise ContractViolation("OUTPUT_CONTRACT", "sequence factorization descriptor drifted")
    if experiment.supported_modes != ("A",) or experiment.primary_unit_id != "Appendix_C":
        raise ContractViolation("OUTPUT_CONTRACT", "sequence factorization must be Appendix C mode A")
    if tuple(spec.key for spec in experiment.parameter_specs) != FACTORIZATION_PARAMETER_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "sequence factorization parameters drifted")
    if experiment.limits.product_parameter_keys != ("vocabulary_count", "position_count"):
        raise ContractViolation("INVALID_PARAMETER", "sequence factorization cap drifted")
    if experiment.limits.max_parameter_product != 64:
        raise ContractViolation("INVALID_PARAMETER", "sequence factorization cap drifted")
    assumptions = " ".join(experiment.assumptions)
    if "AC-M15" not in assumptions or "AC-M16" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "sequence factorization attribution drifted")
    if "512" not in assumptions or "514" not in assumptions or "Appendix C" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "sequence factorization attribution drifted")
    if "section 8" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "sequence factorization attribution drifted")
    if "input caps" not in assumptions or "basis-point" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "sequence factorization convention drifted")
    if "empty initial prefix" not in assumptions or "exact fraction" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "sequence factorization convention drifted")
    if "explicit score masking" not in assumptions or "supplementary" not in assumptions:
        raise ContractViolation("OUTPUT_CONTRACT", "sequence factorization supplementary drifted")
    if len(experiment.source_refs) != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "sequence factorization attribution drifted")
    source = experiment.source_refs[0]
    if (
        source.section_label != "AC-M15-AC-M16"
        or source.printed_pages.start != 512
        or source.printed_pages.end != 514
        or source.code_ids != ()
        or source.source_revision != "V15"
        or source.unit_id != "Appendix_C"
        or source.implementation_class != "supplementary"
        or source.correction_ids != ()
    ):
        raise ContractViolation("OUTPUT_CONTRACT", "sequence factorization attribution drifted")
