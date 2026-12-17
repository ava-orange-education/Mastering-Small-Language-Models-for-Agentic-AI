"""Packaged catalog, coordinator, and export for fixed-compute allocation."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest

_EXPERIMENT = "ch01.fixed_compute_allocation"


def _request(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "compute_flops": 24000.0,
        "flops_per_parameter_token": 3.0,
        "parameter_counts": [20, 40],
        "tokens_per_parameter": 20.0,
    }
    values.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id=_EXPERIMENT,
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def test_r04_discovery_and_invalid_input_do_not_run_the_handler() -> None:
    application = compose()
    discovered = application.catalog.discover()
    assert [item.experiment_id for item in discovered] == [
        "ch01.kv_cache_estimator",
        "ch01.weight_memory_budget",
        _EXPERIMENT,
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
    assert discovered[0].limits.max_parameter_product == 8_000_000
    application.catalog.discover()
    with pytest.raises(ContractViolation, match="does not execute") as caught:
        application.catalog.resolve_handler(_EXPERIMENT)
    assert caught.value.code == "UNKNOWN_EXPERIMENT"
    rejected = application.coordinator.submit(
        "session-a",
        _request("empty", parameter_counts=[]),
    )
    assert rejected.state == "rejected"
    assert rejected.diagnostic is not None
    assert rejected.diagnostic.code == "INVALID_PARAMETER"
    assert application.fixed_handler.calls == 0
    assert application.handler.calls == 0
    assert application.weight_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r04_explicit_submit_exports_the_committed_allocation() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("allocation"))
    assert committed.state == "succeeded"
    assert committed.result is not None
    assert committed.resolved_request is not None
    table = next(item for item in committed.result.outputs if item.output_id == "allocation_sweep")
    assert table.table is not None
    assert [row[0].value for row in table.table.rows] == [20, 40]
    assert [row[1].value for row in table.table.rows] == [400.0, 200.0]
    intersection_n = next(
        item for item in committed.result.outputs if item.output_id == "intersection_parameter_count"
    )
    intersection_d = next(
        item for item in committed.result.outputs if item.output_id == "intersection_training_tokens"
    )
    assert intersection_n.scalar is not None and intersection_n.scalar.value == 20.0
    assert intersection_d.scalar is not None and intersection_d.scalar.value == 400.0
    assert application.fixed_handler.calls == 1
    assert application.handler.calls == 0
    assert application.weight_handler.calls == 0
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "analytical_fixed_compute_allocation"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].section_label == "C01-M01 Figure 1.1"
    assert provenance.source_refs[0].printed_pages.start == 2
    assert provenance.source_refs[0].printed_pages.end == 3
    assert provenance.source_refs[0].source_revision == "V15"
    text = " ".join(provenance.limitations)
    assert "C = k * N * D" in text
    assert "1e-12" in text
    assert "not an empirical optimum" in text
    parameters = committed.resolved_request.parameters
    assert parameters["compute_flops"] == 24000.0
    assert parameters["flops_per_parameter_token"] == 3.0
    assert parameters["parameter_counts"] == (20, 40)
    assert parameters["tokens_per_parameter"] == 20.0
    assert parameters["sweep_count"] == 2
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch01.fixed_compute_required_outputs" and check.scope == "per_run"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    replay = application.coordinator.submit("session-a", _request("allocation"))
    assert replay.run_id == committed.run_id
    assert application.fixed_handler.calls == 1
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/allocation.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    exported = ExportEnvelope.model_validate(json.loads(payload.decode("utf-8")))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    assert exported.normalized_parameters["parameter_counts"] == [20, 40]
    body = payload.decode("utf-8")
    assert "C01-M01 Figure 1.1" in body
    assert "400.0" in body
    assert "resources/" not in body
    assert "Traceback" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run("session-b", committed.run_id, "exports/stolen.json")
    assert denied.value.code == "POLICY_DENIED"
    assert application.fixed_handler.calls == 1
    assert application.storage.publish_count == 1


def test_r04_unsupported_arithmetic_does_not_commit_success() -> None:
    application = compose()
    rejected = application.coordinator.submit(
        "session-a",
        _request(
            "overflow",
            compute_flops=1.0,
            flops_per_parameter_token=1e308,
            parameter_counts=[10**18],
            tokens_per_parameter=1.0,
        ),
    )
    assert rejected.state == "rejected"
    assert rejected.state != "succeeded"
    assert rejected.result is None
    assert application.fixed_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]
