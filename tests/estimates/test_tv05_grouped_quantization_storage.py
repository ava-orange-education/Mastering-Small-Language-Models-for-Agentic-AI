"""Independent checks for grouped quantization storage estimates."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.grouped_quantization_storage import _descriptor as descriptor
from utm_lab.estimates.grouped_quantization_storage import (
    estimate_grouped_quantization_storage,
    resolve_grouped_quantization_storage,
)

_TOLERANCE = 1e-12


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "rows": 2,
        "cols": 5,
        "group_width": 3,
        "bits": 3,
        "scale_bytes": 2,
        "zero_point_bytes": 1,
        "baseline_bytes_per_weight": 2,
    }
    payload.update(overrides)
    return payload


def test_tv05_primary_byte_accounting() -> None:
    result = estimate_grouped_quantization_storage(_request())
    assert result.weight_count == 10
    assert result.groups_per_row == 2
    assert result.group_count == 4
    assert result.ideal_payload_bytes == 4
    assert result.baseline_bytes == 20
    assert result.short_tail.padded_code_slots == 0
    assert result.short_tail.payload_bytes == 6
    assert result.short_tail.metadata_bytes == 12
    assert result.short_tail.total_bytes == 18
    assert result.short_tail.signed_byte_savings == 2
    _close(result.short_tail.baseline_to_estimate_ratio, 10 / 9)
    assert result.padded_tail.padded_code_slots == 2
    assert result.padded_tail.payload_bytes == 8
    assert result.padded_tail.metadata_bytes == 12
    assert result.padded_tail.total_bytes == 20
    assert result.padded_tail.signed_byte_savings == 0
    _close(result.padded_tail.baseline_to_estimate_ratio, 1)
    assert result.evidence_kind == "analytical"


def test_tv05_divisible_width_and_negative_savings() -> None:
    divisible = estimate_grouped_quantization_storage(
        _request(cols=6, zero_point_bytes=0)
    )
    assert divisible.weight_count == 12
    assert divisible.group_count == 4
    assert divisible.ideal_payload_bytes == 5
    assert divisible.baseline_bytes == 24
    assert divisible.short_tail.payload_bytes == divisible.padded_tail.payload_bytes == 8
    assert divisible.short_tail.metadata_bytes == 8
    assert divisible.short_tail.total_bytes == divisible.padded_tail.total_bytes == 16
    assert divisible.short_tail.padded_code_slots == divisible.padded_tail.padded_code_slots == 0
    wide = estimate_grouped_quantization_storage(
        _request(
            rows=1,
            cols=1,
            group_width=8,
            bits=2,
            scale_bytes=2,
            zero_point_bytes=1,
            baseline_bytes_per_weight=1,
        )
    )
    assert wide.short_tail.total_bytes == 4
    assert wide.padded_tail.total_bytes == 5
    assert wide.short_tail.signed_byte_savings == -3
    assert wide.padded_tail.signed_byte_savings == -4
    assert wide.padded_tail.padded_code_slots == 7
    assert wide.short_tail.padded_code_slots == 0


def test_tv05_rejects_malformed_storage_inputs() -> None:
    experiment = descriptor()
    cases = [
        (_request(rows=None), "rows rejects explicit null"),
        (_request(rows=True), "rows requires an int"),
        (_request(cols=5.0), "cols requires an int"),
        (_request(rows=0), "rows must be positive"),
        (_request(cols=0), "cols must be positive"),
        (_request(group_width=0), "group width must be positive"),
        (_request(group_width=-1), "group width must be positive"),
        (_request(bits=True), "bits requires an int"),
        (_request(bits=1), "bit width is outside"),
        (_request(bits=9), "bit width is outside"),
        (_request(scale_bytes=0), "scale bytes must be positive"),
        (_request(zero_point_bytes=-1), "zero-point bytes must be nonnegative"),
        (_request(baseline_bytes_per_weight=0), "baseline bytes must be positive"),
    ]
    for payload, message in cases:
        with pytest.raises(ContractViolation, match=message):
            resolve_grouped_quantization_storage(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_grouped_quantization_storage(payload)


def test_tv05_accepts_and_rejects_storage_bounds() -> None:
    experiment = descriptor()
    base = {
        "rows": 1,
        "cols": 1,
        "group_width": 1,
        "bits": 2,
        "scale_bytes": 1,
        "zero_point_bytes": 0,
        "baseline_bytes_per_weight": 1,
    }
    admitted = [
        {**base, "rows": 4},
        {**base, "cols": 8, "group_width": 8},
        {**base, "group_width": 8},
        {**base, "scale_bytes": 4},
        {**base, "zero_point_bytes": 4},
        {**base, "baseline_bytes_per_weight": 4},
        {**base, "rows": 4, "cols": 4, "group_width": 4},
        {**base, "rows": 4, "cols": 3, "group_width": 1},
        {**base, "rows": 3, "cols": 1, "group_width": 8, "bits": 8},
        {
            **base,
            "rows": 4,
            "cols": 3,
            "group_width": 1,
            "scale_bytes": 2,
            "zero_point_bytes": 1,
            "baseline_bytes_per_weight": 4,
        },
        {
            **base,
            "rows": 4,
            "cols": 4,
            "group_width": 4,
            "scale_bytes": 1,
            "baseline_bytes_per_weight": 4,
        },
    ]
    for payload in admitted:
        resolve_grouped_quantization_storage(experiment, payload)
    rejected = [
        ({**base, "rows": 5}, "row count exceeds"),
        ({**base, "cols": 9}, "column count exceeds"),
        ({**base, "group_width": 9}, "group width exceeds"),
        ({**base, "scale_bytes": 5}, "scale bytes exceed"),
        ({**base, "zero_point_bytes": 5}, "zero-point bytes exceed"),
        ({**base, "baseline_bytes_per_weight": 5}, "baseline bytes exceed"),
        ({**base, "rows": 4, "cols": 5, "group_width": 5}, "logical weights exceed"),
        ({**base, "rows": 4, "cols": 4, "group_width": 1}, "group count exceeds"),
        ({**base, "rows": 4, "cols": 1, "group_width": 8, "bits": 8}, "arithmetic magnitude exceeds"),
        (
            {
                **base,
                "rows": 4,
                "cols": 3,
                "group_width": 1,
                "scale_bytes": 2,
                "zero_point_bytes": 2,
                "baseline_bytes_per_weight": 4,
            },
            "serialized storage exceeds",
        ),
        (
            {
                **base,
                "rows": 2,
                "cols": 8,
                "group_width": 8,
                "scale_bytes": 1,
                "baseline_bytes_per_weight": 4,
            },
            "ratio exceeds",
        ),
    ]
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve_grouped_quantization_storage(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_grouped_quantization_storage(payload)
