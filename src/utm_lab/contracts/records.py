"""E07, E09, E11, E13, and E15 records. Validation only; no coordinator."""

import math
import re
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from utm_lab.contracts.descriptors import (
    ExperimentDescriptor,
    OutputSpec,
    SourceReference,
)
from utm_lab.contracts.diagnostics import (
    CheckEvidence,
    Diagnostic,
    require_known_schema,
)
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.ports import ProgressEvent, RunState
from utm_lab.contracts.requests import PreflightReport
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.text import assert_public_text, assert_relative_storage_key

_SHA256 = re.compile(r"[0-9a-f]{64}")
_TABLE_ROW_CEILING = 100
_TABLE_COLUMN_CEILING = 32


class ColumnSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    column_id: StrictStr
    value_type: Literal["int", "finite_float", "tagged_scalar"]
    unit: StrictStr | None = None


class TablePayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    column_ids: tuple[str, ...]
    columns: tuple[ColumnSpec, ...]
    rows: tuple[tuple[ScalarValue, ...], ...]
    total_count: StrictInt
    truncated: StrictBool
    row_limit: StrictInt

    @model_validator(mode="after")
    def bounded_rectangular_table(self) -> "TablePayload":
        if len(self.column_ids) != len(set(self.column_ids)):
            raise ValueError("column ids must be unique")
        if [column.column_id for column in self.columns] != list(self.column_ids):
            raise ValueError("column declarations must follow column_ids")
        if not 1 <= self.row_limit <= _TABLE_ROW_CEILING:
            raise ValueError("table row_limit is outside the contract bound")
        if not 1 <= len(self.column_ids) <= _TABLE_COLUMN_CEILING:
            raise ValueError("table column count is outside the contract bound")
        if len(self.rows) > self.row_limit:
            raise ValueError("table records exceed the declared row limit")
        width = len(self.column_ids)
        for row in self.rows:
            if len(row) != width:
                raise ValueError("table row width does not match the columns")
            for cell, column in zip(row, self.columns, strict=True):
                _check_cell(column.value_type, cell)
        if self.truncated:
            if self.total_count < len(self.rows):
                raise ValueError("truncated tables must report a total of at least the preview")
        elif self.total_count != len(self.rows):
            raise ValueError("an untruncated table total must match its rows")
        return self


def _check_cell(value_type: str, cell: ScalarValue) -> None:
    if value_type == "tagged_scalar":
        return
    if cell.state != "finite" or cell.value is None:
        raise ValueError("table cell does not match the column schema")
    if value_type == "int" and type(cell.value) is not int:
        raise ValueError("table cell does not match the column schema")
    if value_type == "finite_float" and type(cell.value) is not float:
        raise ValueError("table cell does not match the column schema")


class OutputValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_id: StrictStr
    scalar: ScalarValue | None = None
    table: TablePayload | None = None

    @model_validator(mode="after")
    def one_payload(self) -> "OutputValue":
        if (self.scalar is None) == (self.table is None):
            raise ValueError("an output carries exactly one payload")
        return self


class LifecycleEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: StrictStr
    sequence: StrictInt
    state: RunState
    observed_at: StrictStr | None = None
    stage: StrictStr
    message: StrictStr | None = None

    @model_validator(mode="after")
    def nonnegative_sequence(self) -> "LifecycleEvent":
        if self.sequence < 0:
            raise ValueError("event sequence must be nonnegative")
        if self.message is not None:
            assert_public_text(self.message, "lifecycle message")
        return self


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: StrictStr
    request_digest: StrictStr
    state: RunState
    sequence: StrictInt
    created_at: StrictStr | None = None
    started_at: StrictStr | None = None
    ended_at: StrictStr | None = None
    preflight: PreflightReport | None = None
    events: tuple[LifecycleEvent, ...] = ()
    terminal_diagnostic: Diagnostic | None = None
    progress: tuple[ProgressEvent, ...] = ()

    @model_validator(mode="after")
    def record_shape(self) -> "RunRecord":
        if self.sequence < 0:
            raise ValueError("record sequence must be nonnegative")
        sequences = [event.sequence for event in self.events]
        if sequences != sorted(sequences) or len(sequences) != len(set(sequences)):
            raise ValueError("event sequences must be unique and nondecreasing")
        for event in self.events:
            if event.run_id != self.run_id:
                raise ValueError("event run id does not match the record")
        return self


class ArtifactRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: StrictStr
    owning_run_id: StrictStr
    logical_type: StrictStr
    media_type: StrictStr
    storage_key: StrictStr
    byte_size: StrictInt
    sha256: StrictStr

    @model_validator(mode="after")
    def controlled_key(self) -> "ArtifactRef":
        if self.byte_size < 0:
            raise ValueError("artifact size cannot be negative")
        if _SHA256.fullmatch(self.sha256) is None:
            raise ValueError("artifact sha256 must be 64 lowercase hex characters")
        assert_relative_storage_key(self.storage_key)
        return self


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_id: Literal["utm.contracts"] = "utm.contracts"
    contract_schema_version: StrictStr
    experiment_id: StrictStr
    experiment_version: StrictStr
    implementation_class: Literal["source_derived", "adapted", "supplementary"]
    source_refs: tuple[SourceReference, ...]
    resolved_inputs_digest: StrictStr
    fixture_id: StrictStr
    fixture_revision: StrictStr
    fixture_hash: StrictStr
    seed_policy: StrictStr
    library_versions: tuple[tuple[str, str], ...] = ()
    dependency_profile: StrictStr
    backend: StrictStr | None
    device: StrictStr | None
    dtype: StrictStr | None
    model_applicable: StrictBool
    model_id: StrictStr | None = None
    model_revision: StrictStr | None = None
    tokenizer_revision: StrictStr | None = None
    adapter_revision: StrictStr | None = None
    quantization: StrictStr | None = None
    evidence_scope: StrictStr
    limitations: tuple[str, ...] = ()

    @model_validator(mode="after")
    def public_provenance(self) -> "Provenance":
        require_known_schema(self.contract_schema_version)
        if _SHA256.fullmatch(self.fixture_hash) is None:
            raise ValueError("fixture hash must be sha256")
        if _SHA256.fullmatch(self.resolved_inputs_digest) is None:
            raise ValueError("resolved input digest must be sha256")
        model_fields = (
            self.model_id,
            self.model_revision,
            self.tokenizer_revision,
            self.adapter_revision,
            self.quantization,
        )
        if not self.model_applicable and any(field is not None for field in model_fields):
            raise ValueError("mode A provenance leaves model fields not applicable")
        for text in (self.evidence_scope, self.dependency_profile, *self.limitations):
            assert_public_text(text, "provenance")
        return self


class ResultEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_id: Literal["utm.contracts"] = "utm.contracts"
    contract_schema_version: StrictStr
    run_id: StrictStr
    request_digest: StrictStr
    experiment_id: StrictStr
    experiment_version: StrictStr
    terminal_state: Literal["succeeded", "failed", "cancelled", "rejected", "unsupported"]
    provenance: Provenance
    outputs: tuple[OutputValue, ...]
    checks: tuple[CheckEvidence, ...]
    warnings: tuple[str, ...] = ()
    artifact_refs: tuple[ArtifactRef, ...] = ()

    @model_validator(mode="after")
    def unique_outputs(self) -> "ResultEnvelope":
        require_known_schema(self.contract_schema_version)
        output_ids = [output.output_id for output in self.outputs]
        if len(output_ids) != len(set(output_ids)):
            raise ValueError("output ids must be unique")
        for warning in self.warnings:
            assert_public_text(warning, "warning")
        return self


def _export_sequence(value: tuple[object, ...] | list[object]) -> list[object]:
    if any(isinstance(entry, (list, tuple)) and not isinstance(entry, (str, bytes)) for entry in value):
        string_rows = _string_rows(value)
        if string_rows is not None:
            return string_rows
        rows: list[list[int | float]] = []
        width: int | None = None
        for entry in value:
            if not isinstance(entry, (list, tuple)) or isinstance(entry, (str, bytes)):
                raise TypeError("exported matrices must be rectangular")
            row = [_finite_export_number(number) for number in entry]
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("exported matrices must be rectangular")
            rows.append(row)
        return rows
    if all(type(entry) is bool for entry in value):
        return [bool(entry) for entry in value]
    if value and all(type(entry) is str for entry in value):
        return [str(entry) for entry in value]
    return [_finite_export_number(entry) for entry in value]


def _string_rows(value: tuple[object, ...] | list[object]) -> list[list[str]] | None:
    rows: list[list[str]] = []
    for entry in value:
        if not isinstance(entry, (list, tuple)) or isinstance(entry, (str, bytes)):
            return None
        if any(type(item) is not str for item in entry):
            return None
        rows.append([str(item) for item in entry])
    return rows


def _finite_export_number(value: object) -> int | float:
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("exported sweep entries must be finite numbers")


class ExportEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_id: Literal["utm.contracts"] = "utm.contracts"
    contract_schema_version: StrictStr
    run_id: StrictStr
    terminal_state: Literal["succeeded", "failed", "cancelled", "rejected", "unsupported"]
    normalized_parameters: dict[
        str,
        StrictInt
        | StrictStr
        | StrictBool
        | float
        | list[StrictInt | float]
        | list[list[StrictInt | float]]
        | list[list[StrictStr]]
        | list[StrictBool]
        | list[StrictStr],
    ]
    provenance: Provenance
    results: ResultEnvelope
    artifact_manifest: tuple[ArtifactRef, ...] = ()

    @field_validator("normalized_parameters", mode="before")
    @classmethod
    def sweeps_remain_finite_numbers(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(item, (list, tuple)) and not isinstance(item, (str, bytes)):
                cleaned[key] = _export_sequence(item)
            else:
                cleaned[key] = item
        return cleaned

    @model_validator(mode="after")
    def known_export(self) -> "ExportEnvelope":
        require_known_schema(self.contract_schema_version)
        return self


class ComparisonReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_ids: tuple[str, ...]
    compatibility: Literal["compatible", "incompatible", "partially_compatible"]
    metric_id: StrictStr
    metric_revision: StrictStr
    units: StrictStr
    matched_fixture: StrictStr
    varied_factors: tuple[str, ...] = ()
    excluded_outputs: tuple[str, ...] = ()
    exclusion_reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def public_comparison(self) -> "ComparisonReport":
        if len(self.run_ids) < 2:
            raise ValueError("a comparison names at least two runs")
        for reason in self.exclusion_reasons:
            assert_public_text(reason, "exclusion reason")
        return self


def validate_result_envelope(
    envelope: ResultEnvelope,
    experiment: ExperimentDescriptor,
) -> None:
    """Apply descriptor-owned check rules. Evidence flags cannot waive them."""
    if envelope.experiment_id != experiment.experiment_id:
        raise ContractViolation("OUTPUT_CONTRACT", "envelope experiment does not match")
    if envelope.experiment_version != experiment.experiment_version:
        raise ContractViolation("OUTPUT_CONTRACT", "envelope experiment revision does not match")
    if envelope.terminal_state != "succeeded":
        _accept_truthful_non_success(envelope)
        return
    _require_passed_outputs(envelope, experiment)
    _require_mandatory_per_run_passes(envelope, experiment)


def _accept_truthful_non_success(envelope: ResultEnvelope) -> None:
    for evidence in envelope.checks:
        if evidence.status in {"fail", "not_run", "not_applicable"} and not evidence.reason:
            raise ContractViolation(
                "OUTPUT_CONTRACT",
                "unexecuted or failed checks must keep an explicit reason",
            )


def _require_passed_outputs(envelope: ResultEnvelope, experiment: ExperimentDescriptor) -> None:
    outputs = {output.output_id: output for output in envelope.outputs}
    for spec in experiment.output_specs:
        if not spec.required:
            continue
        output = outputs.get(spec.output_id)
        if output is None or not _output_matches(spec, output):
            raise ContractViolation(
                "OUTPUT_CONTRACT",
                f"required output {spec.output_id} is missing or invalid",
            )


def _require_mandatory_per_run_passes(
    envelope: ResultEnvelope,
    experiment: ExperimentDescriptor,
) -> None:
    declared = [
        check
        for check in experiment.relevant_checks
        if check.scope == "per_run" and check.mandatory
    ]
    per_run = [evidence for evidence in envelope.checks if evidence.scope == "per_run"]
    by_id: dict[str, CheckEvidence] = {}
    for evidence in per_run:
        if evidence.check_id in by_id:
            raise ContractViolation("OUTPUT_CONTRACT", "duplicate per-run check evidence")
        by_id[evidence.check_id] = evidence
    for check in declared:
        evidence = by_id.get(check.check_id)
        if evidence is None or evidence.revision != check.revision or evidence.status != "pass":
            raise ContractViolation(
                "OUTPUT_CONTRACT",
                f"mandatory per-run check {check.check_id} must be present and passed",
            )


def _output_matches(spec: OutputSpec, output: OutputValue) -> bool:
    if spec.value_type == "int":
        return (
            output.scalar is not None
            and output.scalar.state == "finite"
            and type(output.scalar.value) is int
        )
    if spec.value_type == "finite_float":
        scalar = output.scalar
        return scalar is not None and scalar.state == "finite" and type(scalar.value) is float
    if spec.value_type == "table":
        return output.table is not None and output.table.column_ids == spec.column_ids
    return False
