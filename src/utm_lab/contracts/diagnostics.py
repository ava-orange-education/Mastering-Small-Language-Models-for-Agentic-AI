"""E14 diagnostics and check evidence."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    model_validator,
)

from utm_lab.contracts.serialize import assert_schema_version
from utm_lab.contracts.text import assert_public_text

DiagnosticCode = Literal[
    "INVALID_PARAMETER",
    "UNKNOWN_EXPERIMENT",
    "POLICY_DENIED",
    "CAPABILITY_UNAVAILABLE",
    "RESOURCE_LIMIT",
    "TIME_LIMIT",
    "NUMERICAL_DOMAIN",
    "OUTPUT_CONTRACT",
    "CANCEL_REQUESTED",
    "CANCELLED",
    "TOOL_FAILURE",
    "ARTIFACT_FAILURE",
    "CLEANUP_FAILURE",
    "INTERNAL_ERROR",
]
CheckScope = Literal["per_run", "reference_validation", "empirical_qualification"]
CheckStatus = Literal["pass", "fail", "not_run", "not_applicable"]


class Diagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: DiagnosticCode
    severity: Literal["error", "warning", "info"]
    stage: StrictStr
    message: StrictStr
    parameter_id: StrictStr | None = None
    output_id: StrictStr | None = None
    recoverable: StrictBool
    detail: StrictStr | None = None
    cause_category: StrictStr
    suggested_action: StrictStr

    @model_validator(mode="after")
    def public_text(self) -> "Diagnostic":
        assert_public_text(self.message, "message")
        assert_public_text(self.suggested_action, "suggested_action")
        if self.detail is not None:
            assert_public_text(self.detail, "detail")
        return self


class CheckDeclaration(BaseModel):
    """Authoritative check requirement on an experiment descriptor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    check_id: StrictStr
    revision: StrictStr
    scope: CheckScope
    mandatory: StrictBool


class CheckEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    check_id: StrictStr
    revision: StrictStr
    scope: CheckScope
    status: CheckStatus
    expected_summary: StrictStr | None = None
    actual_summary: StrictStr | None = None
    tolerance_rationale: StrictStr | None = None
    mandatory: StrictBool
    evidence_reference: StrictStr | None = None
    reason: StrictStr | None = None

    @model_validator(mode="after")
    def skipped_checks_keep_a_reason(self) -> "CheckEvidence":
        if self.status in {"not_run", "not_applicable", "fail"} and not self.reason:
            raise ValueError("failed or unexecuted checks require an explicit reason")
        for text in (self.expected_summary, self.actual_summary, self.reason):
            if text is not None:
                assert_public_text(text, "check evidence")
        return self


def require_known_schema(version: str) -> None:
    assert_schema_version(version)
    if version != "0.1.0":
        raise ValueError("B02 reader accepts contract schema 0.1.0 only")


class SchemaHeader(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_id: Literal["utm.contracts"] = "utm.contracts"
    contract_schema_version: StrictStr = Field(default="0.1.0")

    @model_validator(mode="after")
    def known_schema(self) -> "SchemaHeader":
        require_known_schema(self.contract_schema_version)
        return self
