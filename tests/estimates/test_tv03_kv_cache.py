"""TV03 — independent KV-cache fixtures. Expected numbers are literals."""

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.kv_cache import estimate_kv_cache

_REFERENCE = {
    "batch": 1,
    "layers": 12,
    "kv_heads": 4,
    "head_dim": 64,
    "bytes_per_element": 2,
}
_ONES = {
    "batch": 1,
    "layers": 1,
    "kv_heads": 1,
    "head_dim": 1,
    "cached_tokens": 1,
    "bytes_per_element": 1,
}


def test_tv03_reference_lengths_match_independent_byte_and_mib_fixtures() -> None:
    short = estimate_kv_cache({**_REFERENCE, "cached_tokens": 512})
    long = estimate_kv_cache({**_REFERENCE, "cached_tokens": 1024})
    assert type(short.kv_cache_bytes) is int
    assert short.kv_cache_bytes == 6_291_456
    assert type(short.kv_cache_mib) is float
    assert short.kv_cache_mib == 6.0
    assert type(long.kv_cache_bytes) is int
    assert long.kv_cache_bytes == 12_582_912
    assert long.kv_cache_mib == 12.0
    assert short.outputs[0].scalar is not None
    assert short.outputs[0].scalar.value == 6_291_456
    assert short.outputs[1].scalar is not None
    assert short.outputs[1].scalar.value == 6.0


def test_tv03_all_ones_is_two_bytes() -> None:
    estimate = estimate_kv_cache(_ONES)
    assert estimate.kv_cache_bytes == 2
    assert estimate.kv_cache_mib == 0.0000019073486328125


def test_tv03_omitted_raw_inputs_use_declared_defaults() -> None:
    estimate = estimate_kv_cache({})
    assert estimate.kv_cache_bytes == 6_291_456
    assert estimate.kv_cache_mib == 6.0


@pytest.mark.parametrize(
    "key",
    ["batch", "layers", "kv_heads", "head_dim", "cached_tokens", "bytes_per_element"],
)
def test_tv03_each_factor_scales_the_all_ones_payload(key: str) -> None:
    scaled = dict(_ONES)
    scaled[key] = 3
    estimate = estimate_kv_cache(scaled)
    assert estimate.kv_cache_bytes == 6
    assert type(estimate.kv_cache_bytes) is int


def test_tv03_product_cap_accepts_the_inclusive_boundary_and_rejects_above_it() -> None:
    # 8*10*10*10*10*100 is the declared product 8000000. The next integer is above it.
    boundary = {
        "layers": 8,
        "kv_heads": 10,
        "head_dim": 10,
        "batch": 10,
        "cached_tokens": 10,
        "bytes_per_element": 100,
    }
    accepted = estimate_kv_cache(boundary)
    assert type(accepted.kv_cache_bytes) is int
    assert accepted.kv_cache_bytes > 0
    below = dict(boundary)
    below["bytes_per_element"] = 99
    assert type(estimate_kv_cache(below).kv_cache_bytes) is int
    above = dict(boundary)
    above["bytes_per_element"] = 101
    with pytest.raises(ContractViolation, match="cap") as caught:
        estimate_kv_cache(above)
    assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_per_parameter_maximum_is_inclusive() -> None:
    accepted = dict(_ONES)
    accepted["layers"] = 1_000_000
    assert type(estimate_kv_cache(accepted).kv_cache_bytes) is int
    rejected = dict(_ONES)
    rejected["layers"] = 1_000_001
    with pytest.raises(ContractViolation, match="maximum") as caught:
        estimate_kv_cache(rejected)
    assert caught.value.code == "INVALID_PARAMETER"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("layers", True),
        ("layers", 1.0),
        ("cached_tokens", "512"),
        ("batch", None),
        ("head_dim", 0),
        ("kv_heads", -1),
        ("bytes_per_element", False),
    ],
)
def test_tv03_invalid_inputs_are_rejected_before_an_estimate(key: str, value: object) -> None:
    raw = dict(_ONES)
    raw[key] = value
    with pytest.raises(ContractViolation) as caught:
        estimate_kv_cache(raw)
    assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_outputs_are_labelled_analytical_payload_estimates() -> None:
    estimate = estimate_kv_cache(_ONES)
    assert estimate.evidence_kind == "analytical"
    assert estimate.label == "analytical KV-cache payload estimate"
    assert [output.output_id for output in estimate.outputs] == ["kv_cache_bytes", "kv_cache_mib"]
    assert estimate.outputs[0].scalar is not None and estimate.outputs[0].scalar.unit == "bytes"
    assert estimate.outputs[1].scalar is not None and estimate.outputs[1].scalar.unit == "MiB"
    text = " ".join(estimate.assumptions)
    assert "All layers share the declared dimensions." in estimate.assumptions
    assert "Cached sequences have equal length." in estimate.assumptions
    assert "model weights" in text
    assert "activations" in text
    assert "runtime workspaces" in text
    assert "measured" not in estimate.label


def test_tv03_packaged_catalog_stays_metadata_only() -> None:
    catalog = load_catalog()
    experiment = catalog.discover()[0]
    assert experiment.experiment_id == "ch01.kv_cache_estimator"
    assert experiment.availability == "available"
    assert experiment.limits.max_parameter_product == 8_000_000
    assert experiment.limits.product_parameter_keys == (
        "layers",
        "kv_heads",
        "head_dim",
        "batch",
        "cached_tokens",
        "bytes_per_element",
    )
    with pytest.raises(ContractViolation, match="does not execute"):
        catalog.resolve_handler(experiment.experiment_id)
    with pytest.raises(ContractViolation, match="does not execute"):
        catalog.execute(experiment.experiment_id)
