"""Parameter, page, path, and request-field rejection."""

import math

import pytest
from pydantic import ValidationError

from tests.fixtures.synthetic import defaults, experiment, resolved_request
from utm_lab.contracts.descriptors import PrintedPages, SourceReference
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import ParameterSpec, resolve_parameters
from utm_lab.contracts.records import ArtifactRef
from utm_lab.contracts.requests import RunRequest
from utm_lab.contracts.scalars import MetricValue, ScalarValue


def test_empty_raw_input_resolves_each_default_once() -> None:
    resolved = resolved_request({})
    assert resolved.parameters == defaults()


def test_partial_raw_input_overrides_preset_and_defaults() -> None:
    resolved = resolved_request({"cached_tokens": 128}, preset_id="batch_override")
    assert resolved.parameters["cached_tokens"] == 128
    assert resolved.parameters["batch"] == 2
    assert resolved.parameters["layers"] == 12


def test_explicit_override_precedes_preset() -> None:
    resolved = resolved_request({"batch": 1}, preset_id="batch_override")
    assert resolved.parameters["batch"] == 1


@pytest.mark.parametrize("key", list(defaults()))
def test_explicit_null_is_rejected_for_each_chapter1_parameter(key: str) -> None:
    with pytest.raises(ContractViolation, match="explicit null") as caught:
        resolved_request({key: None})
    assert caught.value.code == "INVALID_PARAMETER"


def test_bool_negative_zero_expression_and_unknown_field_are_rejected() -> None:
    current = experiment()
    with pytest.raises(ContractViolation):
        resolved_request({"layers": True})
    with pytest.raises(ContractViolation):
        resolved_request({"cached_tokens": -1})
    with pytest.raises(ContractViolation):
        resolved_request({"batch": 0})
    with pytest.raises(ContractViolation):
        resolved_request({"layers": "2*12"})
    with pytest.raises(ContractViolation, match="unknown"):
        resolved_request({"extra": 1})
    with pytest.raises(ContractViolation, match="cap"):
        resolved_request({"cached_tokens": 10_000})
    assert current.availability == "available"


def test_pages_outside_range_reversed_range_and_unknown_unit_are_rejected() -> None:
    with pytest.raises(ValidationError):
        SourceReference(
            unit_id="Chapter_01",
            printed_pages=PrintedPages(start=1, end=17),
            section_label="KV cache size",
            source_revision="V15",
            implementation_class="supplementary",
        )
    with pytest.raises(ValidationError):
        PrintedPages(start=10, end=1)
    with pytest.raises(ValidationError):
        SourceReference(
            unit_id="Chapter_99",
            printed_pages=PrintedPages(start=1, end=2),
            section_label="Missing unit",
            source_revision="V15",
            implementation_class="supplementary",
        )


def test_private_paths_are_rejected() -> None:
    with pytest.raises(ValidationError):
        SourceReference(
            unit_id="Chapter_01",
            printed_pages=PrintedPages(start=1, end=16),
            section_label="resources/knowledge/Chapter_01.md",
            source_revision="V15",
            implementation_class="supplementary",
        )
    with pytest.raises(ValidationError):
        ArtifactRef(
            artifact_id="artifact-1",
            owning_run_id="run-1",
            logical_type="json",
            media_type="application/json",
            storage_key="../exports/result.json",
            byte_size=1,
            sha256="a" * 64,
        )


def test_tagged_scalar_and_metric_rules() -> None:
    with pytest.raises(ValidationError):
        ScalarValue(state="finite", value=True)
    with pytest.raises(ValidationError):
        ScalarValue(state="finite", value=math.nan)
    with pytest.raises(ValidationError):
        ScalarValue(state="positive_infinity", value=1, reason_code="overflow")
    assert ScalarValue(state="undefined", reason_code="zero_denominator").value is None
    with pytest.raises(ValidationError):
        MetricValue(
            metric_id="quality",
            revision="0.1.0",
            definition="Synthetic metric",
            unit="score",
            value=ScalarValue(state="finite", value=1),
            direction="higher",
            aggregation="none",
            semantic_axis="example",
            evidence_kind="measured",
            measurement_scope="none",
        )


def test_unknown_request_field_and_major_schema_mismatch() -> None:
    with pytest.raises(ValidationError):
        RunRequest(
            contract_schema_version="0.1.0",
            action_id="action-1",
            experiment_id="ch01.kv_cache_estimator",
            experiment_version="0.1.0",
            mode="A",
            unexpected=True,
        )
    with pytest.raises(ValidationError, match="major schema mismatch"):
        RunRequest(
            contract_schema_version="1.0.0",
            action_id="action-1",
            experiment_id="ch01.kv_cache_estimator",
            experiment_version="0.1.0",
            mode="A",
        )


def test_ragged_matrix_and_inactive_field_are_rejected() -> None:
    matrix = ParameterSpec(
        key="weights",
        type="numeric_matrix",
        has_default=False,
        required=True,
        nullable=False,
        max_rows=2,
        max_cols=2,
        description="Synthetic matrix.",
    )
    with pytest.raises(ContractViolation, match="ragged"):
        resolve_parameters((matrix,), {"weights": [[1, 2], [3]]}, mode="A")
    inactive = ParameterSpec(
        key="layers",
        type="int",
        has_default=True,
        default=12,
        required=True,
        nullable=False,
        minimum=1,
        maximum=20,
        active=False,
        description="Inactive field.",
    )
    with pytest.raises(ContractViolation, match="inactive"):
        resolve_parameters((inactive,), {"layers": 12}, mode="A")


def test_signed_zero_is_canonicalized_only_when_declared() -> None:
    spec = ParameterSpec(
        key="scale",
        type="float",
        has_default=False,
        required=True,
        nullable=False,
        minimum=-1.0,
        maximum=1.0,
        signed_zero_irrelevant=True,
        description="Synthetic scale.",
    )
    resolved = resolve_parameters((spec,), {"scale": -0.0}, mode="A")
    assert math.copysign(1.0, resolved["scale"]) == 1.0
    preserved = spec.model_copy(update={"signed_zero_irrelevant": False})
    raw = resolve_parameters((preserved,), {"scale": -0.0}, mode="A")
    assert math.copysign(1.0, raw["scale"]) == -1.0
