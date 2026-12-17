"""Independent fixtures for synthetic dataset-snapshot gates."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import dataset_snapshot_validation as snapshots
from utm_lab.estimates.dataset_snapshot_validation import (
    _FIXTURES,
    estimate_dataset_snapshot,
)

_PASS = ("pass", "pass", "pass", "pass", "pass")
_SCHEMA_FAIL = ("fail", "not_run", "not_run", "not_run", "not_run")
_FIELDS = ("content_id", "split", "label", "policy_allowed")


def test_baseline_shape_passes_every_gate() -> None:
    rows = _FIXTURES["baseline"]
    assert len(rows) == 4
    assert len({row["content_id"] for row in rows}) == 4
    assert all(tuple(row) == _FIELDS for row in rows)
    assert all(row["policy_allowed"] is True for row in rows)
    assert {(row["split"], row["label"]) for row in rows} == {
        ("train", "positive"),
        ("train", "negative"),
        ("eval", "positive"),
        ("eval", "negative"),
    }
    with pytest.raises(TypeError):
        rows[0]["label"] = "other"  # type: ignore[index]
    baseline = estimate_dataset_snapshot({"fixture": "baseline"})
    assert baseline.statuses == _PASS
    assert baseline.snapshot_passed == 1
    assert baseline.record_count == 4
    assert baseline.pass_count == 5
    assert baseline.fail_count == 0
    assert baseline.not_run_count == 0


def test_each_fixture_fails_only_its_corresponding_gate() -> None:
    missing = estimate_dataset_snapshot({"fixture": "missing_field"})
    empty = estimate_dataset_snapshot({"fixture": "empty_snapshot"})
    assert missing.statuses == _SCHEMA_FAIL
    assert empty.statuses == _SCHEMA_FAIL
    assert missing.record_count == 1
    assert empty.record_count == 0
    assert missing.snapshot_passed == 0 and empty.snapshot_passed == 0
    assert missing.not_run_count == 4 and empty.not_run_count == 4
    expected = {
        "duplicate_content": 1,
        "unknown_label": 2,
        "false_policy": 3,
        "missing_label": 4,
    }
    counts = {"duplicate_content": 4, "unknown_label": 5, "false_policy": 4, "missing_label": 4}
    for name, index in expected.items():
        report = estimate_dataset_snapshot({"fixture": name})
        assert report.snapshot_passed == 0
        assert report.record_count == counts[name]
        assert report.fail_count == 1 and report.not_run_count == 0
        assert report.statuses[index] == "fail"
        assert all(status == "pass" for place, status in enumerate(report.statuses) if place != index)


def test_unknown_selectors_fail_before_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("snapshot validation ran")

    monkeypatch.setattr(snapshots, "evaluate_dataset_snapshot", _blocked)
    rejected = (
        {"fixture": "other"},
        {"fixture": ""},
        {"fixture": "Baseline"},
        {"fixture": " baseline"},
        {"fixture": None},
        {"fixture": True},
        {"fixture": 1},
        {"fixture": "baseline", "note": 1},
        {"fixture": "baseline", "selector_length": 99},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_dataset_snapshot(values)
    with pytest.raises(ContractViolation):
        estimate_dataset_snapshot({})
    assert calls == []
