"""E10 tagged scalars and metric values."""

import math
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from utm_lab.contracts.errors import invalid
from utm_lab.contracts.text import assert_public_text

ScalarState = Literal[
    "finite",
    "positive_infinity",
    "negative_infinity",
    "undefined",
    "unavailable",
    "invalid",
]
EvidenceKind = Literal[
    "analytical",
    "simulation",
    "synthetic_observation",
    "measured",
]


class ScalarValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    state: ScalarState
    value: StrictInt | StrictFloat | None = None
    unit: StrictStr | None = None
    reason_code: StrictStr | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_bool_value(cls, data: object) -> object:
        if isinstance(data, dict) and isinstance(data.get("value"), bool):
            invalid("bool is not a numeric scalar")
        return data

    @model_validator(mode="after")
    def one_state(self) -> "ScalarValue":
        if self.unit is not None:
            assert_public_text(self.unit, "unit")
        if self.state == "finite":
            if self.reason_code is not None or self.value is None:
                raise ValueError("finite scalars carry a numeric value and no reason")
            if isinstance(self.value, float) and not math.isfinite(self.value):
                raise ValueError("finite scalars reject nonfinite values")
            return self
        if self.value is not None or not self.reason_code:
            raise ValueError("nonfinite scalars carry a reason and no numeric value")
        assert_public_text(self.reason_code, "reason_code")
        return self


class Uncertainty(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: StrictStr
    sample_count: StrictInt
    low: float
    high: float

    @model_validator(mode="after")
    def finite_bounds(self) -> "Uncertainty":
        if self.sample_count < 1:
            raise ValueError("sample_count must be positive")
        if not math.isfinite(self.low) or not math.isfinite(self.high):
            raise ValueError("uncertainty bounds must be finite")
        return self


class MetricValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_id: StrictStr
    revision: StrictStr
    definition: StrictStr
    unit: StrictStr
    value: ScalarValue
    direction: Literal["higher", "lower", "none"]
    aggregation: StrictStr
    denominator: StrictInt | None = None
    valid_count: StrictInt | None = None
    semantic_axis: StrictStr
    evidence_kind: EvidenceKind
    measurement_scope: StrictStr
    uncertainty: Uncertainty | None = None
    evidence_reference: StrictStr | None = None

    @model_validator(mode="after")
    def measured_needs_evidence(self) -> "MetricValue":
        assert_public_text(self.definition, "definition")
        assert_public_text(self.measurement_scope, "measurement_scope")
        if self.evidence_kind == "measured" and not self.evidence_reference:
            raise ValueError("measured metrics require an evidence reference")
        if self.evidence_reference is not None:
            assert_public_text(self.evidence_reference, "evidence_reference")
        return self
