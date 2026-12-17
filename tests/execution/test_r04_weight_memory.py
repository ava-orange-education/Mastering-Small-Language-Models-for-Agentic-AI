"""Packaged catalog, coordinator, and export for the weight budget."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest
from utm_lab.contracts.units import NORMATIVE_UNITS

_EXPERIMENT = "ch01.weight_memory_budget"


def _request(action_id: str, **overrides: object) -> RunRequest:
    values = {
        "resident_parameter_count": 3_000_000_000,
        "bits_per_parameter": 4,
        "kv_cache_bytes": 400_000_000,
        "runtime_bytes": 500_000_000,
        "usable_budget_bytes": 4_000_000_000,
        "weight_overhead_bytes": 300_000_000,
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


def _output(snapshot: object, output_id: str) -> object:
    result = snapshot.result  # type: ignore[attr-defined]
    assert result is not None
    matches = [item for item in result.outputs if item.output_id == output_id]
    assert len(matches) == 1 and matches[0].scalar is not None
    return matches[0].scalar.value


def test_r04_discovery_does_not_execute_either_experiment() -> None:
    application = compose()
    assert [item.unit_id for item in application.catalog.units] == [
        unit.unit_id for unit in NORMATIVE_UNITS
    ]
    assert len(application.catalog.units) == 21
    discovered = application.catalog.discover()
    assert [item.experiment_id for item in discovered] == [
        "ch01.kv_cache_estimator",
        _EXPERIMENT,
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
    kv = discovered[0]
    assert kv.limits.max_parameter_product == 8_000_000
    assert kv.limits.product_parameter_keys == (
        "layers",
        "kv_heads",
        "head_dim",
        "batch",
        "cached_tokens",
        "bytes_per_element",
    )
    application.catalog.discover()
    assert application.handler.calls == 0
    assert application.weight_handler.calls == 0
    assert application.fixed_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]
    for experiment_id in ("ch01.kv_cache_estimator", _EXPERIMENT):
        with pytest.raises(ContractViolation, match="does not execute") as caught:
            application.catalog.resolve_handler(experiment_id)
        assert caught.value.code == "UNKNOWN_EXPERIMENT"


def test_r04_explicit_submit_replay_and_pre_execution_rejection() -> None:
    application = compose()
    committed = application.coordinator.submit("session-a", _request("budget"))
    assert committed.state == "succeeded"
    assert _output(committed, "total_bytes") == 2_700_000_000
    assert _output(committed, "signed_headroom_bytes") == 1_300_000_000
    assert type(_output(committed, "total_bytes")) is int
    assert application.weight_handler.calls == 1
    assert application.handler.calls == 0
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _request("budget"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.weight_handler.calls == 1
    rejected = application.coordinator.submit(
        "session-a",
        _request("both-zero", overhead_percent="0"),
    )
    assert rejected.state == "rejected"
    assert rejected.diagnostic is not None
    assert rejected.diagnostic.code == "INVALID_PARAMETER"
    assert application.weight_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    result = committed.result
    assert result is not None and committed.resolved_request is not None
    provenance = result.provenance
    assert provenance.evidence_scope == "analytical_weight_memory_budget"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].section_label == "C01-M03 Weight and memory budget"
    assert provenance.source_refs[0].printed_pages.start == 4
    assert provenance.source_refs[0].printed_pages.end == 5
    assert provenance.source_refs[1].printed_pages.start == 13
    assert provenance.source_refs[1].source_revision == "V15"
    assert committed.resolved_request.parameters["overhead_representation"] == "bytes"
    assert "weight_overhead_bytes" in committed.resolved_request.parameters
    text = " ".join(provenance.limitations)
    assert "caller-supplied" in text
    assert "not a measured allocation" in text
    passed = [
        check
        for check in result.checks
        if check.check_id == "ch01.weight_required_outputs" and check.scope == "per_run"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"


def test_r04_export_reuses_the_committed_result_and_is_session_scoped() -> None:
    application = compose()
    snapshot = application.coordinator.submit("session-a", _request("budget"))
    artifact = application.coordinator.export_run(
        "session-a",
        snapshot.run_id,
        "exports/session-a/weight.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    exported = ExportEnvelope.model_validate(json.loads(payload.decode("utf-8")))
    assert snapshot.result is not None
    assert exported.provenance == snapshot.result.provenance
    assert exported.results.outputs == snapshot.result.outputs
    assert exported.normalized_parameters["overhead_representation"] == "bytes"
    text = payload.decode("utf-8")
    assert "2700000000" in text
    assert "C01-M03 Weight and memory budget" in text
    assert "resources/" not in text
    assert "Traceback" not in text
    try:
        application.coordinator.export_run("session-b", snapshot.run_id, "exports/stolen.json")
    except ContractViolation as exc:
        assert exc.code == "POLICY_DENIED"
    else:
        raise AssertionError("another session exported the run")
    assert application.weight_handler.calls == 1
    assert application.storage.publish_count == 1
