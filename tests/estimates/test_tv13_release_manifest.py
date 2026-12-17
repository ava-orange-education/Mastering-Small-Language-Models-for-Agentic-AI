"""Independent fixtures for a synthetic release-manifest fingerprint."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import release_manifest_fingerprint as manifest
from utm_lab.estimates.release_manifest_fingerprint import estimate_release_manifest

_KEYS = (
    "weights",
    "tokenizer",
    "dataset_lineage",
    "configuration",
    "evaluation_report",
    "serving_specification",
)
_PRIMARY = "ee977adae62fbdda0c23c7caf69d9b72f14d0e05e3af6df4447f52bc9c5c90d4"
_SERVING = "b030eb327c5b8eee28b0912c0532859fcb5f517f61bdf5bb901dc0bc4245490a"


def test_field_order_and_reversed_order_share_one_fingerprint() -> None:
    primary = estimate_release_manifest(_digits())
    assert primary.schema_version == 1
    assert primary.byte_count == 537
    assert primary.fingerprint == _PRIMARY
    assert primary.component_count == 6
    payload = manifest.canonical_manifest_bytes(primary.model_dump())
    assert payload.endswith(b"}")
    assert not payload.endswith(b"\n")
    reversed_values = dict(reversed(list(_digits().items())))
    assert list(reversed_values) != list(_KEYS)
    again = estimate_release_manifest(reversed_values)
    assert again.fingerprint == _PRIMARY
    assert manifest.canonical_manifest_bytes(again.model_dump()) == payload
    changed = estimate_release_manifest({**_digits(), "serving_specification": "7" * 64})
    assert changed.byte_count == 537
    assert changed.fingerprint == _SERVING
    assert changed.fingerprint != _PRIMARY


def test_malformed_digests_fail_before_the_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("fingerprint ran")

    monkeypatch.setattr(manifest, "evaluate_release_manifest", _blocked)
    monkeypatch.setattr(manifest, "canonical_manifest_bytes", _blocked)
    uppercase = {**_digits(), "weights": "A" * 64}
    nonhex = {**_digits(), "tokenizer": "g" * 64}
    short = {**_digits(), "configuration": "1" * 63}
    long = {**_digits(), "evaluation_report": "2" * 65}
    rejected = (
        uppercase,
        nonhex,
        short,
        long,
        {**_digits(), "dataset_lineage": 1},
        {**_digits(), "weights": True},
        {**_digits(), "tokenizer": None},
        {**_digits(), "note": "1" * 64},
        {**_digits(), "component_count": 7},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_release_manifest(values)
    missing = {key: value for key, value in _digits().items() if key != "serving_specification"}
    with pytest.raises(ContractViolation):
        estimate_release_manifest(missing)
    assert calls == []


def _digits() -> dict[str, str]:
    return {key: str(index) * 64 for index, key in enumerate(_KEYS, start=1)}
