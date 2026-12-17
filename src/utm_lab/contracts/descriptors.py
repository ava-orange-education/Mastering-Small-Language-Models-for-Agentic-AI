"""E01 and E02 descriptors, including output and visualization declarations."""

import re
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictInt,
    StrictStr,
    model_validator,
)

from utm_lab.contracts.diagnostics import CheckDeclaration, require_known_schema
from utm_lab.contracts.parameters import (
    ModeName,
    ParameterSpec,
    check_parameter_value,
    is_active,
)
from utm_lab.contracts.text import assert_public_text
from utm_lab.contracts.units import UNITS_BY_ID

_EXPERIMENT_ID = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+")
_CODE_ID = re.compile(r"Code \d+\.\d+\.[A-Za-z0-9]+")
ImplementationClass = Literal["source_derived", "adapted", "supplementary"]


class PrintedPages(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    start: StrictInt
    end: StrictInt

    @model_validator(mode="after")
    def ordered(self) -> "PrintedPages":
        if self.end < self.start:
            raise ValueError("printed page range is reversed")
        return self


class SourceReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    unit_id: StrictStr
    printed_pages: PrintedPages
    section_label: StrictStr
    entity_ids: tuple[str, ...] = ()
    code_ids: tuple[str, ...] = ()
    source_revision: StrictStr
    implementation_class: ImplementationClass
    correction_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def pages_and_public_labels(self) -> "SourceReference":
        unit = UNITS_BY_ID.get(self.unit_id)
        if unit is None:
            raise ValueError(f"unknown unit id: {self.unit_id}")
        pages = self.printed_pages
        if pages.start < unit.page_start or pages.end > unit.page_end:
            raise ValueError("printed pages fall outside the V15 unit range")
        assert_public_text(self.section_label, "section_label")
        assert_public_text(self.source_revision, "source_revision")
        for code_id in self.code_ids:
            if _CODE_ID.fullmatch(code_id) is None:
                raise ValueError("code id is not a Code x.y.ext identifier")
        return self


class UnitDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    unit_id: StrictStr
    title: StrictStr
    display_order: StrictInt
    objectives: tuple[str, ...] = ()
    prerequisite_unit_ids: tuple[str, ...] = ()
    experiment_ids: tuple[str, ...] = ()
    printed_pages: PrintedPages

    @model_validator(mode="after")
    def matches_v15_unit(self) -> "UnitDescriptor":
        unit = UNITS_BY_ID.get(self.unit_id)
        if unit is None:
            raise ValueError(f"unknown unit id: {self.unit_id}")
        if self.title != unit.title or self.display_order != unit.display_order:
            raise ValueError("unit title or book order does not match the V15 table")
        pages = self.printed_pages
        if pages.start != unit.page_start or pages.end != unit.page_end:
            raise ValueError("unit page range does not match the V15 table")
        if self.objectives or self.prerequisite_unit_ids:
            raise ValueError("B02 units do not invent objectives or prerequisites")
        if tuple(self.experiment_ids) != unit.experiment_ids:
            raise ValueError("unit experiment ids do not match the packaged catalog")
        return self


class OutputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_id: StrictStr
    kind: Literal["scalar", "table", "visualization"]
    required: StrictBool
    value_type: Literal["int", "finite_float", "table", "line"]
    unit: StrictStr | None = None
    evidence_kind: Literal[
        "analytical",
        "simulation",
        "synthetic_observation",
        "measured",
    ] | None = None
    column_ids: tuple[str, ...] = ()
    description: StrictStr = ""

    @model_validator(mode="after")
    def public_description(self) -> "OutputSpec":
        assert_public_text(self.description, "description")
        if self.unit is not None:
            assert_public_text(self.unit, "unit")
        if len(set(self.column_ids)) != len(self.column_ids):
            raise ValueError("output column ids must be unique")
        return self


class AxisSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    field: StrictStr
    label: StrictStr
    unit: StrictStr | None = None
    scale: Literal["linear", "log"] = "linear"

    @model_validator(mode="after")
    def public_axis(self) -> "AxisSpec":
        assert_public_text(self.label, "axis label")
        if self.unit is not None:
            assert_public_text(self.unit, "axis unit")
        return self


class VisualizationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal[
        "line",
        "bar",
        "scatter",
        "heatmap",
        "matrix",
        "distribution",
        "graph",
        "timeline",
        "table",
    ]
    payload_ids: tuple[str, ...]
    x: AxisSpec | None = None
    y: AxisSpec | None = None
    series_grouping: StrictStr | None = None
    legend: StrictStr | None = None
    range_min: float | None = None
    range_max: float | None = None
    annotation: StrictStr | None = None
    ordering: StrictStr | None = None
    color_semantics: StrictStr | None = None

    @model_validator(mode="after")
    def no_embedded_markup(self) -> "VisualizationSpec":
        for text in (
            self.series_grouping,
            self.legend,
            self.annotation,
            self.ordering,
            self.color_semantics,
        ):
            if text is not None:
                assert_public_text(text, "visualization text")
        log_x = (
            self.x is not None
            and self.x.scale == "log"
            and self.range_min is not None
            and self.range_min <= 0
        )
        log_y = (
            self.y is not None
            and self.y.scale == "log"
            and self.range_min is not None
            and self.range_min <= 0
        )
        if log_x or log_y:
            raise ValueError("log scale requires a positive declared range")
        return self


class LimitSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_parameter_product: StrictInt
    product_parameter_keys: tuple[str, ...]
    max_wall_time_seconds: float
    max_inline_result_bytes: StrictInt

    @model_validator(mode="after")
    def positive_limits(self) -> "LimitSpec":
        if self.max_parameter_product < 1 or not self.product_parameter_keys:
            raise ValueError("product cap must name the bounded parameters")
        if self.max_wall_time_seconds <= 0:
            raise ValueError("wall time must be positive and finite")
        if self.max_inline_result_bytes < 0:
            raise ValueError("inline result budget cannot be negative")
        return self


class SeedPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: StrictStr
    applicable: StrictBool
    description: StrictStr

    @model_validator(mode="after")
    def public_description(self) -> "SeedPolicy":
        assert_public_text(self.description, "seed policy")
        return self


class Preset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    preset_id: StrictStr
    mode: ModeName
    values: dict[str, StrictInt | StrictBool | StrictStr | float]


class OperationCapability(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    capability_id: StrictStr
    mode: ModeName
    description: StrictStr

    @model_validator(mode="after")
    def public_description(self) -> "OperationCapability":
        assert_public_text(self.description, "capability description")
        return self


class ExperimentDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_id: Literal["utm.contracts"] = "utm.contracts"
    experiment_id: StrictStr
    experiment_version: StrictStr
    contract_schema_version: StrictStr
    primary_unit_id: StrictStr
    related_unit_ids: tuple[str, ...] = ()
    title: StrictStr
    question: StrictStr
    explanation: StrictStr
    assumptions: tuple[str, ...] = ()
    source_refs: tuple[SourceReference, ...]
    supported_modes: tuple[ModeName, ...]
    operation_capabilities: tuple[OperationCapability, ...] = ()
    parameter_specs: tuple[ParameterSpec, ...]
    presets: tuple[Preset, ...] = ()
    output_specs: tuple[OutputSpec, ...]
    visualizations: tuple[VisualizationSpec, ...] = ()
    limits: LimitSpec
    seed_policy: SeedPolicy
    relevant_checks: tuple[CheckDeclaration, ...]
    availability: Literal["planned", "available", "unsupported"]
    reasons: tuple[str, ...] = ()
    fixture_id: StrictStr
    fixture_revision: StrictStr

    @model_validator(mode="after")
    def consistent_descriptor(self) -> "ExperimentDescriptor":
        require_known_schema(self.contract_schema_version)
        if _EXPERIMENT_ID.fullmatch(self.experiment_id) is None:
            raise ValueError("experiment id is not a stable dotted identifier")
        if self.primary_unit_id not in UNITS_BY_ID:
            raise ValueError("unknown primary unit")
        for unit_id in self.related_unit_ids:
            if unit_id not in UNITS_BY_ID:
                raise ValueError("unknown related unit")
        assert_public_text(self.title, "title")
        assert_public_text(self.question, "question")
        assert_public_text(self.explanation, "explanation")
        for assumption in self.assumptions:
            assert_public_text(assumption, "assumption")
        for reason in self.reasons:
            assert_public_text(reason, "availability reason")
        if self.availability == "planned" and not self.reasons:
            raise ValueError("a planned experiment must explain why it has no handler")
        if not self.supported_modes:
            raise ValueError("at least one mode must be declared")
        self._validate_parameters()
        self._validate_outputs()
        return self

    def _validate_parameters(self) -> None:
        keys = [spec.key for spec in self.parameter_specs]
        if len(keys) != len(set(keys)):
            raise ValueError("parameter keys must be unique")
        spec_by_key = {spec.key: spec for spec in self.parameter_specs}
        for preset in self.presets:
            if preset.mode not in self.supported_modes:
                raise ValueError("preset mode is not supported")
            for key, value in preset.values.items():
                spec = spec_by_key.get(key)
                if spec is None:
                    raise ValueError("preset contains an unknown parameter")
                if not is_active(spec, preset.mode):
                    raise ValueError("preset supplies an inactive parameter")
                check_parameter_value(spec, value)
        for key in self.limits.product_parameter_keys:
            if key not in spec_by_key:
                raise ValueError("product cap names an unknown parameter")

    def _validate_outputs(self) -> None:
        output_ids = [spec.output_id for spec in self.output_specs]
        if len(output_ids) != len(set(output_ids)):
            raise ValueError("output ids must be unique")
        columns = {
            spec.output_id: set(spec.column_ids)
            for spec in self.output_specs
            if spec.kind == "table"
        }
        for visual in self.visualizations:
            for payload_id in visual.payload_ids:
                if payload_id not in columns:
                    raise ValueError("visualization references an unknown table payload")
                fields = columns[payload_id]
                for axis in (visual.x, visual.y):
                    if axis is not None and axis.field not in fields:
                        raise ValueError("visualization axis is not a declared payload field")

    def preset_values(self, preset_id: str | None, mode: ModeName) -> dict[str, object]:
        if preset_id is None:
            return {}
        matches = [
            preset for preset in self.presets if preset.preset_id == preset_id and preset.mode == mode
        ]
        if len(matches) != 1:
            raise ValueError("preset id does not match the selected mode")
        return dict(matches[0].values)
