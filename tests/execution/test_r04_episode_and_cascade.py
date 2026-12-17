"""Packaged catalog, coordinator, and export for latency and cascade cost."""

import json

import pytest

from utm_lab.bootstrap import compose
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import ExportEnvelope
from utm_lab.contracts.requests import RunRequest


def _latency(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "repeat_counts": [100],
        "inference_ms": [200.0],
        "tool_use_ms": [0.0],
        "retrieval_ms": [0.0],
        "other_ms": [0.0],
    }
    values.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id="ch01.sequential_episode_latency",
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def _cascade(action_id: str, **overrides: object) -> RunRequest:
    values: dict[str, object] = {
        "request_volume": 3,
        "cost_unit": "common-cost-unit",
        "route_ids": [1, 2, 3],
        "basis_points": [7_000, 2_000, 1_000],
        "complete_path_costs": [2.0, 5.0, 20.0],
    }
    values.update(overrides)
    return RunRequest(
        contract_schema_version="0.1.0",
        action_id=action_id,
        experiment_id="ch01.expected_cascade_cost",
        experiment_version="0.1.0",
        mode="A",
        parameter_overrides=values,
    )


def _scalar(snapshot: object, output_id: str) -> object:
    result = snapshot.result  # type: ignore[attr-defined]
    assert result is not None
    matches = [item for item in result.outputs if item.output_id == output_id]
    assert len(matches) == 1 and matches[0].scalar is not None
    return matches[0].scalar.value


def test_r04_discovery_invokes_neither_new_handler() -> None:
    application = compose()
    assert [item.experiment_id for item in application.catalog.discover()][-100:] == [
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
    assert application.catalog.discover()[0].limits.max_parameter_product == 8_000_000
    for experiment_id in (
        "ch01.sequential_episode_latency",
        "ch01.expected_cascade_cost",
    ):
        with pytest.raises(ContractViolation, match="does not execute") as caught:
            application.catalog.resolve_handler(experiment_id)
        assert caught.value.code == "UNKNOWN_EXPERIMENT"
    assert application.latency_handler.calls == 0
    assert application.cascade_handler.calls == 0
    assert application.handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]


def test_r04_latency_submit_replay_and_scoped_export() -> None:
    application = compose()
    rejected = application.coordinator.submit("session-a", _latency("empty", repeat_counts=[]))
    assert rejected.state == "rejected"
    assert application.latency_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]
    committed = application.coordinator.submit("session-a", _latency("episode"))
    assert committed.state == "succeeded"
    assert _scalar(committed, "cumulative_inference_ms") == 20_000.0
    assert _scalar(committed, "episode_latency_ms") == 20_000.0
    assert committed.result is not None and committed.resolved_request is not None
    inference = next(item for item in committed.result.outputs if item.output_id == "cumulative_inference_ms")
    assert inference.scalar is not None and inference.scalar.unit == "ms"
    assert application.latency_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _latency("episode"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.latency_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "analytical_sequential_episode_latency"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].printed_pages.start == 3
    assert provenance.source_refs[1].printed_pages.start == 12
    text = " ".join(provenance.limitations)
    assert "do not overlap" in text
    assert "C01-M02" in provenance.source_refs[0].section_label
    assert committed.resolved_request.parameters["repeat_counts"] == (100,)
    assert committed.resolved_request.parameters["inference_ms"] == (200.0,)
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch01.latency_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/latency.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    exported = ExportEnvelope.model_validate(json.loads(payload.decode("utf-8")))
    assert exported.provenance == provenance
    assert exported.results.outputs == committed.result.outputs
    body = payload.decode("utf-8")
    assert "20000.0" in body
    assert "do not overlap" in body
    assert "resources/" not in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run("session-b", committed.run_id, "exports/stolen-latency.json")
    assert denied.value.code == "POLICY_DENIED"
    assert application.latency_handler.calls == 1
    assert application.storage.publish_count == 1


def test_r04_cascade_submit_replay_and_scoped_export() -> None:
    application = compose()
    rejected = application.coordinator.submit(
        "session-a",
        _cascade("bad-share", basis_points=[7_000, 2_000, 999]),
    )
    assert rejected.state == "rejected"
    assert rejected.result is None
    assert application.cascade_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]
    committed = application.coordinator.submit("session-a", _cascade("cascade"))
    assert committed.state == "succeeded"
    assert committed.result is not None and committed.resolved_request is not None
    table = next(item for item in committed.result.outputs if item.output_id == "expected_route_counts")
    assert table.table is not None
    assert [row[1].value for row in table.table.rows] == [2.1, 0.6, 0.3]
    assert [row[1].unit for row in table.table.rows] == ["requests", "requests", "requests"]
    assert _scalar(committed, "expected_cost_per_request") == 4.4
    assert _scalar(committed, "expected_total_cost") == 13.2
    per_request = next(
        item for item in committed.result.outputs if item.output_id == "expected_cost_per_request"
    )
    assert per_request.scalar is not None and per_request.scalar.unit == "common-cost-unit per request"
    assert application.cascade_handler.calls == 1
    assert application.latency_handler.calls == 0
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    replay = application.coordinator.submit("session-a", _cascade("cascade"))
    assert replay.run_id == committed.run_id
    assert replay.result == committed.result
    assert application.cascade_handler.calls == 1
    assert application.runtime.acquire_count == 1  # type: ignore[attr-defined]
    provenance = committed.result.provenance
    assert provenance.evidence_scope == "analytical_expected_cascade_cost"
    assert provenance.resolved_inputs_digest == committed.resolved_request.request_digest
    assert provenance.source_refs[0].section_label == "C01-M05 Expected cascade cost"
    assert provenance.source_refs[0].printed_pages.start == 7
    assert provenance.source_refs[0].printed_pages.end == 10
    text = " ".join(provenance.limitations)
    assert "mutually exclusive and exhaustive" in text
    assert "does not add separate stage or review charges" in text
    assert committed.resolved_request.parameters["basis_points"] == (7_000, 2_000, 1_000)
    passed = [
        check
        for check in committed.result.checks
        if check.check_id == "ch01.cascade_required_outputs"
    ]
    assert len(passed) == 1 and passed[0].status == "pass" and passed[0].revision == "0.1.0"
    artifact = application.coordinator.export_run(
        "session-a",
        committed.run_id,
        "exports/session-a/cascade.json",
    )
    payload = application.storage.read(artifact.storage_key)
    assert payload is not None
    body = payload.decode("utf-8")
    exported = ExportEnvelope.model_validate(json.loads(body))
    assert exported.results.outputs == committed.result.outputs
    assert exported.provenance == provenance
    assert "2.1" in body and "0.6" in body and "0.3" in body and "13.2" in body
    with pytest.raises(ContractViolation) as denied:
        application.coordinator.export_run("session-b", committed.run_id, "exports/stolen-cascade.json")
    assert denied.value.code == "POLICY_DENIED"
    assert application.cascade_handler.calls == 1
    assert application.storage.publish_count == 1


def test_r04_unsupported_arithmetic_does_not_commit_either_experiment() -> None:
    application = compose()
    latency = application.coordinator.submit(
        "session-a",
        _latency("latency-overflow", repeat_counts=[2], inference_ms=[1e308]),
    )
    assert latency.state == "rejected"
    assert latency.result is None
    cascade = application.coordinator.submit(
        "session-a",
        _cascade(
            "cascade-overflow",
            request_volume=10**12,
            route_ids=[1],
            basis_points=[10_000],
            complete_path_costs=[1e308],
        ),
    )
    assert cascade.state == "rejected"
    assert cascade.result is None
    assert application.latency_handler.calls == 0
    assert application.cascade_handler.calls == 0
    assert application.runtime.acquire_count == 0  # type: ignore[attr-defined]
