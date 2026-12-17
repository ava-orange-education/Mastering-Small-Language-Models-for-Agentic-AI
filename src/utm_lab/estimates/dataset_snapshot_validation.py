"""Ordered gates for one immutable synthetic dataset snapshot.

C13-M03, p. 310, and C13-A07 with Code 13.2.py, pp. 310-311, are the public
references. The fixed fixtures and the concrete check rules are supplementary.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import SNAPSHOT_EXPERIMENT_ID

_CHECKS = (
    "schema",
    "duplicates",
    "label_consistency",
    "forbidden_content",
    "distribution_shift",
)
_FIXTURE_NAMES = (
    "baseline",
    "missing_field",
    "empty_snapshot",
    "duplicate_content",
    "unknown_label",
    "false_policy",
    "missing_label",
)
_FIELDS = ("content_id", "split", "label", "policy_allowed")
_SPLITS = frozenset({"train", "eval"})
_LABELS = frozenset({"positive", "negative"})
_PASS = "pass"
_FAIL = "fail"
_NOT_RUN = "not_run"
_CODE = {_PASS: 1, _FAIL: 2, _NOT_RUN: 3}
_FIXTURE = "fixture"
_LENGTH = "selector_length"
_NOT_RUN_TAIL = (_NOT_RUN, _NOT_RUN, _NOT_RUN, _NOT_RUN)


class _Snapshot(NamedTuple):
    fixture: str
    statuses: tuple[str, ...]
    snapshot_passed: int
    record_count: int
    pass_count: int
    fail_count: int
    not_run_count: int


class DatasetSnapshotValidation(BaseModel):
    """Five ordered gate statuses, the pass bit, and sanitized counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fixture: StrictStr
    statuses: tuple[StrictStr, ...]
    snapshot_passed: StrictInt
    record_count: StrictInt
    pass_count: StrictInt
    fail_count: StrictInt
    not_run_count: StrictInt
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_dataset_snapshot(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Accept one known fixture selector before a lease."""
    unknown = set(supplied) - {_FIXTURE, _LENGTH}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    name = _selector(supplied)
    _length(supplied, name)
    return _checked(experiment, {_FIXTURE: name, _LENGTH: len(name)})


def estimate_dataset_snapshot(
    raw: Mapping[str, Any] | None = None,
) -> DatasetSnapshotValidation:
    """Resolve one selector, then run the five snapshot gates."""
    experiment = _descriptor()
    resolved = resolve_dataset_snapshot(experiment, {} if raw is None else raw)
    snapshot = evaluate_dataset_snapshot(resolved[_FIXTURE])
    evidence = snapshot_evidence(snapshot.statuses)
    return DatasetSnapshotValidation(
        fixture=snapshot.fixture,
        statuses=snapshot.statuses,
        snapshot_passed=snapshot.snapshot_passed,
        record_count=snapshot.record_count,
        pass_count=snapshot.pass_count,
        fail_count=snapshot.fail_count,
        not_run_count=snapshot.not_run_count,
        evidence=evidence,
        outputs=_outputs(snapshot),
    )


def evaluate_dataset_snapshot(fixture: str) -> _Snapshot:
    """Run schema first, then the four content gates on one in-memory fixture."""
    records = _FIXTURES[fixture]
    if _schema_ok(records):
        statuses = (
            _PASS,
            _gate(_unique(records)),
            _gate(_labels_allowed(records)),
            _gate(_policies_allowed(records)),
            _gate(_both_labels_in_both_splits(records)),
        )
    else:
        statuses = (_FAIL, *_NOT_RUN_TAIL)
    passed = 1 if statuses == (_PASS, _PASS, _PASS, _PASS, _PASS) else 0
    return _Snapshot(
        fixture=fixture,
        statuses=statuses,
        snapshot_passed=passed,
        record_count=len(records),
        pass_count=statuses.count(_PASS),
        fail_count=statuses.count(_FAIL),
        not_run_count=statuses.count(_NOT_RUN),
    )


def snapshot_evidence(statuses: tuple[str, ...]) -> str:
    """Join the five gate names and statuses without record contents."""
    return ",".join(
        f"{name}={status}" for name, status in zip(_CHECKS, statuses, strict=True)
    )


def _selector(supplied: Mapping[str, Any]) -> str:
    if _FIXTURE not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "fixture is required")
    value = supplied[_FIXTURE]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "fixture rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "fixture requires a string")
    if value not in _FIXTURE_NAMES:
        raise ContractViolation("INVALID_PARAMETER", "fixture is unknown")
    return value


def _length(supplied: Mapping[str, Any], name: str) -> None:
    if _LENGTH not in supplied:
        return
    value = supplied[_LENGTH]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "selector_length rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "selector_length requires an int")
    if value != len(name):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "selector_length is outside the declared range",
        )


def _schema_ok(records: tuple[Mapping[str, Any], ...]) -> bool:
    if len(records) < 1:
        return False
    return all(_record_ok(record) for record in records)


def _record_ok(record: Mapping[str, Any]) -> bool:
    if tuple(record) != _FIELDS:
        return False
    content_id = record["content_id"]
    split = record["split"]
    label = record["label"]
    allowed = record["policy_allowed"]
    if type(content_id) is not str or content_id == "":
        return False
    if type(split) is not str or split not in _SPLITS:
        return False
    if type(label) is not str or label == "":
        return False
    return type(allowed) is bool


def _unique(records: tuple[Mapping[str, Any], ...]) -> bool:
    identifiers = [record["content_id"] for record in records]
    return len(identifiers) == len(set(identifiers))


def _labels_allowed(records: tuple[Mapping[str, Any], ...]) -> bool:
    return all(record["label"] in _LABELS for record in records)


def _policies_allowed(records: tuple[Mapping[str, Any], ...]) -> bool:
    return all(record["policy_allowed"] is True for record in records)


def _both_labels_in_both_splits(records: tuple[Mapping[str, Any], ...]) -> bool:
    covered = {
        split: {record["label"] for record in records if record["split"] == split}
        for split in _SPLITS
    }
    return all(_LABELS <= labels for labels in covered.values())


def _gate(holds: bool) -> str:
    return _PASS if holds else _FAIL


def _record(**fields: Any) -> Mapping[str, Any]:
    return MappingProxyType(fields)


def _baseline() -> tuple[Mapping[str, Any], ...]:
    return (
        _record(content_id="c1", split="train", label="positive", policy_allowed=True),
        _record(content_id="c2", split="train", label="negative", policy_allowed=True),
        _record(content_id="c3", split="eval", label="positive", policy_allowed=True),
        _record(content_id="c4", split="eval", label="negative", policy_allowed=True),
    )


def _fixtures() -> Mapping[str, tuple[Mapping[str, Any], ...]]:
    baseline = _baseline()
    duplicate = (
        _record(content_id="c1", split="train", label="positive", policy_allowed=True),
        _record(content_id="c2", split="train", label="negative", policy_allowed=True),
        _record(content_id="c1", split="eval", label="positive", policy_allowed=True),
        _record(content_id="c2", split="eval", label="negative", policy_allowed=True),
    )
    unknown = (
        *baseline,
        _record(content_id="c5", split="train", label="neutral", policy_allowed=True),
    )
    false_policy = (
        _record(content_id="c1", split="train", label="positive", policy_allowed=False),
        baseline[1],
        baseline[2],
        baseline[3],
    )
    missing_label = (
        baseline[0],
        baseline[1],
        baseline[2],
        _record(content_id="c4", split="eval", label="positive", policy_allowed=True),
    )
    missing_field = (
        MappingProxyType({"content_id": "c1", "split": "train", "label": "positive"}),
    )
    return MappingProxyType(
        {
            "baseline": baseline,
            "missing_field": missing_field,
            "empty_snapshot": (),
            "duplicate_content": duplicate,
            "unknown_label": unknown,
            "false_policy": false_policy,
            "missing_label": missing_label,
        }
    )


_FIXTURES = _fixtures()


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == SNAPSHOT_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged dataset snapshot descriptor is missing")


def _checked(experiment: ExperimentDescriptor, values: Mapping[str, Any]) -> dict[str, Any]:
    resolved = resolve_parameters(
        experiment.parameter_specs,
        values,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )
    return validate_resolved_parameters(
        experiment.parameter_specs,
        resolved,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )


def _outputs(snapshot: _Snapshot) -> tuple[OutputValue, ...]:
    coded = [
        _count_output(name, _CODE[status])
        for name, status in zip(_CHECKS, snapshot.statuses, strict=True)
    ]
    return (
        *coded,
        _count_output("snapshot_passed", snapshot.snapshot_passed),
        _count_output("record_count", snapshot.record_count),
        _count_output("pass_count", snapshot.pass_count),
        _count_output("fail_count", snapshot.fail_count),
        _count_output("not_run_count", snapshot.not_run_count),
    )


def _count_output(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
