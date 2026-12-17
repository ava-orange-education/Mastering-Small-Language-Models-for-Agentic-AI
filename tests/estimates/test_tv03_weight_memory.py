"""Independent literals for the weight and memory-budget estimate."""

import pytest

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.units import WEIGHT_EXPERIMENT_ID
from utm_lab.estimates.weight_memory import (
    estimate_weight_memory,
    resolve_weight_request,
)

_EIGHT_BILLION = 8_000_000_000
_FOUR_BILLION = 4_000_000_000
_THREE_BILLION = 3_000_000_000


def _scenario(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "resident_parameter_count": _THREE_BILLION,
        "bits_per_parameter": 4,
        "kv_cache_bytes": 400_000_000,
        "runtime_bytes": 500_000_000,
        "usable_budget_bytes": _FOUR_BILLION,
        "weight_overhead_bytes": 300_000_000,
    }
    values.update(overrides)
    return values


def test_tv03_sixteen_bit_raw_weight_is_sixteen_billion_bytes() -> None:
    estimate = estimate_weight_memory(
        _scenario(
            resident_parameter_count=_EIGHT_BILLION,
            bits_per_parameter=16,
            kv_cache_bytes=0,
            runtime_bytes=0,
            usable_budget_bytes=16_000_000_000,
            weight_overhead_bytes=0,
        )
    )
    assert estimate.raw_weight_bytes == 16_000_000_000
    assert estimate.weight_overhead_bytes == 0
    assert estimate.adjusted_weight_bytes == 16_000_000_000
    assert type(estimate.raw_weight_bytes) is int


def test_tv03_four_bit_raw_weight_and_percentage_overheads() -> None:
    base = {
        "resident_parameter_count": _EIGHT_BILLION,
        "bits_per_parameter": 4,
        "kv_cache_bytes": 0,
        "runtime_bytes": 0,
        "usable_budget_bytes": 5_000_000_000,
    }
    raw = estimate_weight_memory({**base, "weight_overhead_bytes": 0})
    twenty = estimate_weight_memory({**base, "overhead_percent": "20"})
    twenty_five = estimate_weight_memory({**base, "overhead_percent": "25"})
    assert raw.raw_weight_bytes == _FOUR_BILLION
    assert twenty.raw_weight_bytes == _FOUR_BILLION
    assert twenty.weight_overhead_bytes == 800_000_000
    assert twenty.adjusted_weight_bytes == 4_800_000_000
    assert twenty.overhead_representation == "percent"
    assert twenty_five.weight_overhead_bytes == 1_000_000_000
    assert twenty_five.adjusted_weight_bytes == 5_000_000_000


def test_tv03_explicit_overhead_total_and_signed_headroom() -> None:
    fitted = estimate_weight_memory(_scenario())
    exact = estimate_weight_memory(_scenario(usable_budget_bytes=2_700_000_000))
    over = estimate_weight_memory(_scenario(usable_budget_bytes=2_600_000_000))
    assert fitted.raw_weight_bytes == 1_500_000_000
    assert fitted.weight_overhead_bytes == 300_000_000
    assert fitted.adjusted_weight_bytes == 1_800_000_000
    assert fitted.total_bytes == 2_700_000_000
    assert fitted.signed_headroom_bytes == 1_300_000_000
    assert exact.signed_headroom_bytes == 0
    assert over.signed_headroom_bytes == -100_000_000
    assert type(over.signed_headroom_bytes) is int
    assert fitted.overhead_representation == "bytes"


def test_tv03_omitted_overhead_is_zero_and_keeps_that_representation() -> None:
    supplied = _scenario()
    del supplied["weight_overhead_bytes"]
    estimate = estimate_weight_memory(supplied)
    experiment = next(
        item for item in load_catalog().discover() if item.experiment_id == WEIGHT_EXPERIMENT_ID
    )
    resolved = resolve_weight_request(experiment, supplied)
    assert estimate.overhead_representation == "none"
    assert resolved["overhead_representation"] == "none"
    assert "weight_overhead_bytes" not in resolved
    assert "overhead_percent" not in resolved
    assert estimate.weight_overhead_bytes == 0
    assert estimate.adjusted_weight_bytes == 1_500_000_000
    assert estimate.raw_weight_bytes == 1_500_000_000


def test_tv03_zero_percentage_is_not_the_omitted_representation() -> None:
    supplied = _scenario()
    del supplied["weight_overhead_bytes"]
    supplied["overhead_percent"] = "0"
    estimate = estimate_weight_memory(supplied)
    assert estimate.overhead_representation == "percent"
    assert estimate.weight_overhead_bytes == 0


def test_tv03_mutual_exclusion_includes_explicit_zero() -> None:
    with pytest.raises(ContractViolation, match="mutually exclusive") as caught:
        estimate_weight_memory(_scenario(weight_overhead_bytes=0, overhead_percent="0"))
    assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_rejects_invalid_types_and_signs() -> None:
    rejected = (
        {"resident_parameter_count": True},
        {"resident_parameter_count": None},
        {"resident_parameter_count": 0},
        {"resident_parameter_count": -1},
        {"bits_per_parameter": False},
        {"bits_per_parameter": 1.0},
        {"kv_cache_bytes": -1},
        {"runtime_bytes": None},
        {"usable_budget_bytes": -1},
        {"weight_overhead_bytes": -1},
        {"weight_overhead_bytes": True},
        {"overhead_percent": float("nan")},
        {"overhead_percent": "inf"},
        {"overhead_percent": "-1"},
        {"overhead_percent": "1e2"},
    )
    for overrides in rejected:
        values = _scenario()
        if "overhead_percent" in overrides:
            del values["weight_overhead_bytes"]
        values.update(overrides)
        with pytest.raises(ContractViolation) as caught:
            estimate_weight_memory(values)
        assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_fractional_raw_bytes_are_rejected() -> None:
    with pytest.raises(ContractViolation, match="raw weight bytes") as caught:
        estimate_weight_memory(_scenario(resident_parameter_count=1, bits_per_parameter=4))
    assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_fractional_percentage_overhead_is_rejected() -> None:
    supplied = _scenario(
        resident_parameter_count=8,
        bits_per_parameter=8,
        kv_cache_bytes=0,
        runtime_bytes=0,
        usable_budget_bytes=8,
    )
    del supplied["weight_overhead_bytes"]
    supplied["overhead_percent"] = "10"
    with pytest.raises(ContractViolation, match="percentage overhead") as caught:
        estimate_weight_memory(supplied)
    assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_decimal_percentage_that_divides_evenly() -> None:
    supplied = _scenario(
        resident_parameter_count=_EIGHT_BILLION,
        bits_per_parameter=4,
        kv_cache_bytes=0,
        runtime_bytes=0,
        usable_budget_bytes=4_500_000_000,
    )
    del supplied["weight_overhead_bytes"]
    supplied["overhead_percent"] = "12.5"
    estimate = estimate_weight_memory(supplied)
    assert estimate.raw_weight_bytes == _FOUR_BILLION
    assert estimate.weight_overhead_bytes == 500_000_000
    assert estimate.adjusted_weight_bytes == 4_500_000_000
    assert estimate.overhead_representation == "percent"


def test_tv03_gb_and_gib_are_labeled_display_conversions() -> None:
    estimate = estimate_weight_memory(_scenario())
    assert estimate.total_bytes == 2_700_000_000
    assert estimate.signed_headroom_bytes == 1_300_000_000
    assert estimate.total_gb == 2.7
    assert estimate.total_gib != 2.7
    gb = next(item for item in estimate.outputs if item.output_id == "total_gb")
    gib = next(item for item in estimate.outputs if item.output_id == "total_gib")
    assert gb.scalar is not None and gb.scalar.unit == "GB" and gb.scalar.value == 2.7
    assert gib.scalar is not None and gib.scalar.unit == "GiB"
    assert gib.scalar.value != gb.scalar.value
    assert estimate.evidence_kind == "analytical"
    assert "measured allocation" in " ".join(estimate.assumptions)
    assert "caller-supplied" in " ".join(estimate.assumptions)
