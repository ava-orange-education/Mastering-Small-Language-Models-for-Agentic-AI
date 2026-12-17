"""Catalog identity, order, and refusal to execute from discovery."""

import pytest

from utm_lab.bootstrap import compose
from utm_lab.catalog.loader import Catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import NORMATIVE_UNITS

EXPECTED = (
    (1, "Chapter_01", "Compact Models in the Post-Scaling Era", 1, 16),
    (2, "Chapter_02", "Anatomy of Transformer Models", 17, 62),
    (3, "Chapter_03", "The Science of Emergent Intelligence", 63, 85),
    (4, "Chapter_04", "Efficient Model Training", 86, 115),
    (5, "Chapter_05", "Quantization Techniques", 116, 135),
    (6, "Chapter_06", "Knowledge Distillation for SLMs", 136, 163),
    (7, "Chapter_07", "Parameter-Efficient Fine-Tuning", 164, 186),
    (8, "Chapter_08", "Foundations of Agentic AI", 187, 210),
    (9, "Chapter_09", "Reasoning Enhancement for Small Models", 211, 227),
    (10, "Chapter_10", "Tool Use and External Function Integration", 228, 250),
    (11, "Chapter_11", "Memory Construction: RAG and Beyond", 251, 279),
    (12, "Chapter_12", "Software Architecture for SLM-Based Systems", 280, 302),
    (13, "Chapter_13", "MLOps for Small Models", 303, 325),
    (14, "Chapter_14", "Deployment Patterns", 326, 348),
    (15, "Chapter_15", "Security and Ethical Considerations", 349, 371),
    (16, "Chapter_16", "End-to-End Agentic Systems", 372, 396),
    (17, "Chapter_17", "Evaluating Agentic SLMs", 397, 418),
    (18, "Chapter_18", "Future Directions in Agentic SLMs", 419, 442),
    (19, "Appendix_A", "Mathematical Language and Core Notation", 443, 468),
    (20, "Appendix_B", "Linear Algebra and Matrix Products for Transformer Models", 469, 499),
    (21, "Appendix_C", "Probability, Distributions, and Statistical Notation", 500, 520),
)


def test_catalog_has_the_exact_v15_units_in_book_order() -> None:
    catalog = compose().catalog
    assert len(catalog.units) == 21
    observed = [
        (
            unit.display_order,
            unit.unit_id,
            unit.title,
            unit.printed_pages.start,
            unit.printed_pages.end,
        )
        for unit in catalog.units
    ]
    assert observed == list(EXPECTED)
    assert [unit.unit_id for unit in catalog.units] == [unit.unit_id for unit in NORMATIVE_UNITS]
    assert len({unit.unit_id for unit in catalog.units}) == 21
    assert [unit.display_order for unit in catalog.units] == list(range(1, 22))
    assert all(unit.objectives == () and unit.prerequisite_unit_ids == () for unit in catalog.units)


def test_available_experiment_is_discoverable_and_catalog_does_not_execute() -> None:
    catalog = compose().catalog
    discovered = catalog.discover()
    assert [item.experiment_id for item in discovered] == [
        "ch01.kv_cache_estimator",
        "ch01.weight_memory_budget",
        "ch01.fixed_compute_allocation",
        "ch01.sequential_episode_latency",
        "ch01.expected_cascade_cost",
        "ch01.gqa_swa_comparison",
        "ch02.single_head_causal_self_attention",
        "ch02.multi_head_causal_self_attention",
        "ch02.rope_relative_position",
        "ch02.token_row_normalization",
        "ch02.position_wise_relu_ffn",
        "ch02.pre_norm_transformer_cell",
        "ch02.kv_cache_attention_parity",
        "ch03.causal_nll_entropy",
        "ch03.feature_superposition",
        "ch03.checkpoint_scoring_comparison",
        "ch03.induction_pattern_completion",
        "ch04.utf8_byte_tokenizer_diagnostic",
        "ch04.minhash_lsh_comparison",
        "ch04.source_mixture_budget",
        "ch04.synthetic_arithmetic_verification",
        "ch04.learning_rate_schedule",
        "ch04.packed_causal_sequences",
        "ch04.dpo_loss_diagnostic",
        "ch05.scalar_affine_quantization",
        "ch05.symmetric_granularity_comparison",
        "ch05.grouped_quantization_storage",
        "ch05.layer_reconstruction_error",
        "ch05.supplied_latency_summary",
        "ch06.temperature_scaled_distillation",
        "ch06.topk_bucketed_kl",
        "ch06.projected_hidden_state_matching",
        "ch07.lora_forward_merge_equivalence",
        "ch07.weighted_lora_composition",
        "ch07.capability_retention_gates",
        "ch08.mock_agent_loop",
        "ch08.bounded_retry_diagnostic",
        "ch08.working_context_budget_planner",
        "ch09.discount_proposal_verification",
        "ch09.dependency_gated_tasks",
        "ch09.masked_categorical_distribution",
        "ch09.bounded_proposal_repair",
        "ch10.typed_tool_dispatch",
        "ch10.verified_tool_chain",
        "ch10.bounded_timeout_recovery",
        "ch10.redacted_tool_step_trace",
        "ch11.overlapping_token_windows",
        "ch11.cosine_top_k_ranking",
        "ch11.reciprocal_rank_fusion",
        "ch11.prefix_context_packing",
        "ch11.scoped_memory_read",
        "ch12.latency_budget_critical_path",
        "ch12.cache_latency_budget",
        "ch12.worker_capacity_sizing",
        "ch12.circuit_breaker_simulation",
        "ch12.gateway_route_admission",
        "ch13.release_manifest_fingerprint",
        "ch13.registry_lineage",
        "ch13.dataset_snapshot_validation",
        "ch13.retraining_review_trigger",
        "ch13.release_acceptance_gate",
        "ch13.canary_promotion_simulation",
        "ch13.feedback_coverage_drift",
        "ch14.synthetic_stream_metrics",
        "ch14.windowed_token_throughput",
        "ch14.memory_domain_capacity",
        "ch14.continuous_batching_simulation",
        "ch15.ticket_action_review_gate",
        "ch15.expected_additive_risk",
        "ch15.schema_violation_rate",
        "ch15.slice_error_rate_comparison",
        "ch15.context_authority_gate",
        "ch16.independent_stage_reliability",
        "ch16.constrained_policy_selection",
        "ch16.bounded_workflow_simulation",
        "ch16.staged_etl_simulation",
        "ch16.gated_e2e_composite_score",
        "ch17.plan_adherence",
        "ch17.retrieval_ranking_metrics",
        "ch17.repeated_run_consistency",
        "ch17.weighted_episode_success",
        "ch17.latency_penalized_episode_score",
        "ch18.utility_per_joule",
        "ch18.constrained_route_selection",
        "ch18.bounded_proposal_validation",
        "ch18.team_latency_proxy",
        "ch18.hardware_cost_tradeoff",
        "appa.finite_mapping_properties",
        "appa.finite_set_operations",
        "appa.vector_distance_and_angle",
        "appa.planar_rotation_equivalence",
        "appa.finite_indexed_aggregation",
        "appb.rectangular_matrix_product",
        "appb.linear_map_basis_and_probes",
        "appb.linear_map_image_and_kernel",
        "appb.vector_projection_and_residual",
        "appb.qkv_projection_shape_ledger",
        "appc.categorical_distribution_and_event_mass",
        "appc.joint_marginal_and_conditional_mass",
        "appc.population_and_weighted_moments",
        "appc.categorical_information_measures",
        "appc.temperature_softmax_and_greedy",
        "appc.autoregressive_sequence_factorization",
    ]
    experiment = discovered[0]
    assert experiment.availability == "available"
    assert experiment.experiment_version == "0.1.0"
    assert experiment.contract_schema_version == "0.1.0"
    assert experiment.limits.max_parameter_product == 8_000_000
    assert "2*L*H*D*B*N*s" in experiment.explanation
    weight = discovered[1]
    assert weight.availability == "available"
    assert weight.experiment_version == "0.1.0"
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        catalog.resolve_handler(experiment.experiment_id)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    with pytest.raises(ContractViolation, match="does not execute") as executed:
        catalog.execute(experiment.experiment_id)
    assert executed.value.code == "UNKNOWN_EXPERIMENT"
    with pytest.raises(ContractViolation, match="does not execute"):
        catalog.resolve_handler(weight.experiment_id)
    with pytest.raises(ContractViolation, match="does not execute"):
        catalog.execute(weight.experiment_id)
    allocation = discovered[2]
    with pytest.raises(ContractViolation, match="does not execute"):
        catalog.resolve_handler(allocation.experiment_id)
    with pytest.raises(ContractViolation, match="does not execute"):
        catalog.execute(allocation.experiment_id)


def test_planned_descriptor_fixture_remains_fail_closed() -> None:
    experiment = compose().catalog.discover()[0]
    planned = experiment.model_copy(
        update={
            "availability": "planned",
            "reasons": ("planned entries have no executable handler",),
        }
    )
    catalog = Catalog(compose().catalog.units, (planned,))
    with pytest.raises(ContractViolation, match="cannot be executed") as caught:
        catalog.resolve_handler(planned.experiment_id)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    with pytest.raises(ContractViolation, match="cannot be executed"):
        catalog.execute(planned.experiment_id)
