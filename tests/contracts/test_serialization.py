"""Canonical serialization and resolved-input preservation."""

import pytest
from pydantic import ValidationError

from tests.fixtures.synthetic import defaults, envelope, resolved_request
from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.ports import CancellationToken, ProgressEvent, RunContext
from utm_lab.contracts.records import ComparisonReport, LifecycleEvent, RunRecord
from utm_lab.contracts.requests import (
    ResolvedRequest,
    mode_a_capability_fixture,
    mode_a_preflight_fixture,
)
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.serialize import canonical_json, parse_strict_json


def _round_trip(model):
    encoded = canonical_json(model.model_dump(mode="json"))
    restored = type(model).model_validate(parse_strict_json(encoded))
    assert restored == model
    return restored


def test_canonical_json_sorts_keys_and_rejects_nonfinite_and_duplicate_keys() -> None:
    assert canonical_json({"b": 1, "a": True, "c": 1.5}) == '{"a":true,"b":1,"c":1.5}'
    with pytest.raises(ValueError, match="NaN"):
        parse_strict_json('{"value": NaN}')
    with pytest.raises(ValueError, match="Infinity"):
        parse_strict_json('{"value": Infinity}')
    with pytest.raises(ValueError, match="duplicate"):
        parse_strict_json('{"a": 1, "a": 2}')


def test_explicit_and_default_resolution_share_a_scientific_digest() -> None:
    automatic = resolved_request({}, run_id="run-auto", action_id="action-auto")
    explicit = resolved_request(defaults(), run_id="run-explicit", action_id="action-explicit")
    assert automatic.parameters == explicit.parameters == defaults()
    assert automatic.request_digest == explicit.request_digest
    assert automatic.run_id != explicit.run_id


@pytest.mark.parametrize("key", list(defaults()))
def test_resolved_values_survive_serialization_and_missing_keys_are_not_restored(key: str) -> None:
    request = resolved_request(defaults(), run_id=f"run-{key}", action_id=f"action-{key}")
    restored = _round_trip(request)
    assert restored.parameters == defaults()
    payload = request.model_dump(mode="json")
    del payload["parameters"][key]
    with pytest.raises(ValidationError, match=key):
        ResolvedRequest.model_validate(payload)


def test_catalog_and_slice_models_round_trip() -> None:
    catalog = load_catalog()
    request = resolved_request()
    result = envelope(request)
    _round_trip(catalog.units[0])
    _round_trip(catalog.experiments[0])
    _round_trip(result)
    _round_trip(ScalarValue(state="invalid", reason_code="nan"))
    _round_trip(catalog.experiments[0].visualizations[0])
    _round_trip(mode_a_capability_fixture("2026-12-10T00:00:00Z")[0])
    _round_trip(mode_a_preflight_fixture(request.request_digest, "2026-12-10T00:00:00Z"))
    _round_trip(
        RunRecord(
            run_id=request.run_id,
            request_digest=request.request_digest,
            state="requested",
            sequence=0,
            events=(
                LifecycleEvent(run_id=request.run_id, sequence=0, state="requested", stage="recorded"),
            ),
        )
    )
    _round_trip(ProgressEvent(stage_id="validate", completed=None, total=None, unit="steps"))
    _round_trip(CancellationToken(token_id="token-1", cancellation_requested=False))
    _round_trip(
        ComparisonReport(
            run_ids=("run-a", "run-b"),
            compatibility="incompatible",
            metric_id="kv_cache_bytes",
            metric_revision="0.1.0",
            units="bytes",
            matched_fixture="ch01.kv_cache_estimator.synthetic",
            exclusion_reasons=("Different evidence kinds.",),
        )
    )
    context = RunContext(run_id=request.run_id, resolved_request=request)
    assert context.rng_port is None
    assert context.clock_port is None
    assert context.progress_sink is None
    assert context.artifact_writer_port is None
    assert "percent" not in ProgressEvent.model_fields
