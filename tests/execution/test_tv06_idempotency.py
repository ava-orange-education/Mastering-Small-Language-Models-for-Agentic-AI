"""TV06 — catalog refusal, replay, conflict, and session isolation."""

import threading

import pytest

from tests.fixtures.mode_a import request, world
from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.requests import RunRequest
from utm_lab.execution.coordinator import Coordinator
from utm_lab.execution.memory import InMemoryStorage
from utm_lab.execution.provenance import ModeAProvenance


def test_tv06_identical_replay_returns_the_original_run() -> None:
    coordinator, handler, runtime, _clock = world()
    first = coordinator.submit("session-a", request())
    second = coordinator.submit("session-a", request())
    assert first.run_id == second.run_id
    assert first.state == "succeeded"
    assert handler.calls == 1
    assert runtime.acquire_count == 1
    assert first.resolved_request is not None
    assert second.resolved_request == first.resolved_request
    assert second.resolved_request.request_digest == first.resolved_request.request_digest


def test_tv06_equivalent_resolved_inputs_replay_the_same_run() -> None:
    coordinator, handler, _runtime, _clock = world()
    first = coordinator.submit("session-a", request())
    explicit = coordinator.submit("session-a", request(value=1))
    assert explicit.run_id == first.run_id
    assert handler.calls == 1
    assert explicit.resolved_request is not None
    assert explicit.resolved_request.parameters["value"] == 1


def test_tv06_conflicting_action_reuse_is_rejected() -> None:
    coordinator, handler, runtime, _clock = world()
    original = coordinator.submit("session-a", request(value=1))
    with pytest.raises(ContractViolation, match="conflicting") as caught:
        coordinator.submit("session-a", request(value=2))
    assert caught.value.code == "POLICY_DENIED"
    replay = coordinator.submit("session-a", request(value=1))
    assert replay.run_id == original.run_id
    assert handler.calls == 1
    assert runtime.acquire_count == 1


def test_tv06_concurrent_identical_submissions_execute_once() -> None:
    coordinator, handler, runtime, _clock = world()
    handler.block = True
    finished = threading.Event()

    def waiter() -> None:
        coordinator.submit("session-a", request())
        finished.set()

    owner = threading.Thread(target=lambda: coordinator.submit("session-a", request()))
    other = threading.Thread(target=waiter)
    owner.start()
    handler.entered.wait(timeout=2)
    other.start()
    assert finished.wait(timeout=2)
    assert handler.calls == 1
    handler.release_gate.set()
    owner.join(timeout=2)
    other.join(timeout=2)
    assert handler.calls == 1
    assert runtime.acquire_count == 1


def test_tv06_sessions_are_isolated() -> None:
    coordinator, handler, _runtime, _clock = world()
    first = coordinator.submit("session-a", request())
    second = coordinator.submit("session-b", request())
    assert first.run_id != second.run_id
    assert handler.calls == 2
    with pytest.raises(ContractViolation, match="not visible"):
        coordinator.snapshot("session-b", first.run_id)
    with pytest.raises(ContractViolation, match="not visible"):
        coordinator.request_cancellation("session-b", first.run_id)
    with pytest.raises(ContractViolation, match="not visible"):
        coordinator.export_run("session-b", first.run_id, "exports/other.json")
    assert coordinator.snapshot("session-a", first.run_id).state == "succeeded"


def test_tv06_rejected_preflight_stays_idempotent_without_a_lease() -> None:
    coordinator, handler, runtime, _clock = world()
    runtime.preflight_status = "rejected"
    first = coordinator.submit("session-a", request())
    second = coordinator.submit("session-a", request())
    assert first.state == "rejected"
    assert second.run_id == first.run_id
    assert handler.calls == 0
    assert runtime.acquire_count == 0
    assert runtime.release_count == 0


def test_tv06_unbound_chapter1_descriptor_is_refused() -> None:
    catalog = load_catalog()
    coordinator = Coordinator(
        catalog=catalog,
        registry={},
        runtime=world()[2],
        clock=world()[3],
        storage=InMemoryStorage(),
        provenance=ModeAProvenance(),
    )
    packaged = catalog.discover()[0]
    submission = RunRequest(
        contract_schema_version="0.1.0",
        action_id="chapter-action",
        experiment_id=packaged.experiment_id,
        experiment_version=packaged.experiment_version,
        mode="A",
    )
    with pytest.raises(ContractViolation, match="no production handler is bound") as caught:
        coordinator.submit("session-a", submission)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    with pytest.raises(ContractViolation, match="does not execute"):
        catalog.resolve_handler(packaged.experiment_id)
    assert packaged.availability == "available"
    assert packaged.experiment_id == "ch01.kv_cache_estimator"
    assert len(catalog.units) == 21
    assert [item.experiment_id for item in catalog.discover()] == [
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
