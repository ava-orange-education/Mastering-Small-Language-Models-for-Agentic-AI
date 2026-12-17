"""Independent GQA and sliding-window fixtures. Expected values are not estimator calls."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.gqa_swa import estimate_gqa_swa
from utm_lab.estimates.kv_cache import estimate_kv_cache


def _reference(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "batch": 1,
        "layers": 12,
        "query_heads": 16,
        "kv_heads": 4,
        "head_dim": 64,
        "bytes_per_element": 2,
        "sequence_length": 512,
        "window_size": 128,
    }
    values.update(overrides)
    return values


def test_tv03_reference_comparison_matches_the_independent_table() -> None:
    estimate = estimate_gqa_swa(_reference())
    assert estimate.full_mha.payload_bytes == 25_165_824
    assert estimate.full_mha.payload_mib == 24.0
    assert estimate.full_mha.causal_pairs == 131_328
    assert estimate.full_gqa.payload_bytes == 6_291_456
    assert estimate.full_gqa.payload_mib == 6.0
    assert estimate.full_gqa.causal_pairs == 131_328
    assert estimate.windowed_gqa.payload_bytes == 1_572_864
    assert estimate.windowed_gqa.payload_mib == 1.5
    assert estimate.windowed_gqa.causal_pairs == 57_408
    assert estimate.outputs[0].scalar is not None
    assert estimate.outputs[0].scalar.unit == "bytes"
    assert estimate.outputs[1].scalar is not None
    assert estimate.outputs[1].scalar.unit == "MiB"
    assert estimate.outputs[2].scalar is not None
    assert estimate.outputs[2].scalar.unit == "pairs"
    text = " ".join(estimate.assumptions)
    assert "ideal eviction" in text
    assert "includes the current token" in text
    assert "not measured latency" in text


def test_tv03_window_edges_and_equal_or_single_kv_heads() -> None:
    current = estimate_gqa_swa(_reference(window_size=1))
    assert current.windowed_gqa.causal_pairs == 512
    assert current.windowed_gqa.payload_bytes == 12_288
    matched = estimate_gqa_swa(_reference(window_size=512))
    wider = estimate_gqa_swa(_reference(window_size=4_096))
    assert matched.windowed_gqa.payload_bytes == matched.full_gqa.payload_bytes == 6_291_456
    assert matched.windowed_gqa.causal_pairs == matched.full_gqa.causal_pairs == 131_328
    assert wider.windowed_gqa.payload_bytes == wider.full_gqa.payload_bytes
    assert wider.windowed_gqa.causal_pairs == wider.full_gqa.causal_pairs
    equal = estimate_gqa_swa(_reference(kv_heads=16))
    assert equal.full_gqa.payload_bytes == equal.full_mha.payload_bytes == 25_165_824
    assert equal.full_gqa.causal_pairs == equal.full_mha.causal_pairs == 131_328
    single = estimate_gqa_swa(_reference(kv_heads=1))
    assert single.full_gqa.payload_bytes == 1_572_864
    assert single.windowed_gqa.payload_bytes == 393_216
    assert single.full_gqa.causal_pairs == 131_328
    assert single.windowed_gqa.causal_pairs == 57_408


def test_tv03_small_causal_enumeration_is_independent() -> None:
    dense: list[tuple[int, int]] = []
    sliding: list[tuple[int, int]] = []
    sequence = 4
    window = 2
    for query in range(sequence):
        for key in range(query + 1):
            dense.append((query, key))
            if query - key < window:
                sliding.append((query, key))
    assert len(dense) == 10
    assert len(sliding) == 7
    estimate = estimate_gqa_swa(
        _reference(
            batch=1,
            layers=1,
            query_heads=1,
            kv_heads=1,
            head_dim=1,
            bytes_per_element=1,
            sequence_length=sequence,
            window_size=window,
        )
    )
    assert estimate.full_mha.causal_pairs == len(dense)
    assert estimate.windowed_gqa.causal_pairs == len(sliding)


@pytest.mark.parametrize(
    "overrides",
    [
        {"batch": True},
        {"batch": None},
        {"batch": 1.0},
        {"batch": "1"},
        {"batch": 0},
        {"batch": -1},
        {"layers": 0},
        {"query_heads": 0},
        {"kv_heads": 0},
        {"head_dim": 0},
        {"bytes_per_element": 0},
        {"sequence_length": 0},
        {"window_size": 0},
        {"kv_heads": 32},
        {"kv_heads": 6},
        {"sequence_length": 65_537},
        {"batch": 1_000_001},
        {"sequence_length": 1_024},
    ],
)
def test_tv03_comparison_rejects_invalid_inputs_and_declared_bounds(overrides: dict[str, object]) -> None:
    with pytest.raises(ContractViolation) as caught:
        estimate_gqa_swa(_reference(**overrides))
    assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_comparison_cap_does_not_replace_the_kv_estimator_cap() -> None:
    admitted = estimate_gqa_swa(_reference())
    assert admitted.full_mha.payload_bytes == 25_165_824
    with pytest.raises(ContractViolation, match="parameter product exceeds the declared cap") as kv_cap:
        estimate_kv_cache(
            {
                "layers": 12,
                "kv_heads": 4,
                "head_dim": 64,
                "batch": 1,
                "cached_tokens": 2_000,
                "bytes_per_element": 2,
            }
        )
    assert kv_cap.value.code == "INVALID_PARAMETER"
    boundary = estimate_gqa_swa(
        _reference(
            batch=1,
            layers=1,
            query_heads=1,
            kv_heads=1,
            head_dim=1,
            bytes_per_element=1,
            sequence_length=65_536,
            window_size=1,
        )
    )
    assert boundary.full_mha.causal_pairs == 2_147_516_416
    assert boundary.windowed_gqa.causal_pairs == 65_536
