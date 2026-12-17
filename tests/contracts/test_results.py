"""Result envelope check enforcement without executing the experiment."""

import pytest

from tests.fixtures.synthetic import (
    check,
    envelope,
    experiment,
    required_outputs,
    resolved_request,
)
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.records import validate_result_envelope
from utm_lab.contracts.serialize import canonical_json, parse_strict_json


def test_succeeded_envelope_accepts_passed_mandatory_checks() -> None:
    result = envelope(resolved_request())
    validate_result_envelope(result, experiment())


@pytest.mark.parametrize("status", ["fail", "not_run", "not_applicable"])
def test_succeeded_envelope_rejects_mandatory_check_that_is_not_pass(status: str) -> None:
    result = envelope(
        resolved_request(),
        checks=(check(status=status, reason="synthetic truthful status"),),
    )
    with pytest.raises(ContractViolation, match="must be present and passed"):
        validate_result_envelope(result, experiment())


def test_succeeded_envelope_rejects_a_missing_mandatory_check() -> None:
    result = envelope(resolved_request(), checks=())
    with pytest.raises(ContractViolation, match="must be present and passed"):
        validate_result_envelope(result, experiment())


def test_changing_the_mandatory_flag_does_not_bypass_the_descriptor() -> None:
    result = envelope(
        resolved_request(),
        checks=(check(status="not_run", mandatory=False, reason="flag flipped"),),
    )
    with pytest.raises(ContractViolation, match="must be present and passed"):
        validate_result_envelope(result, experiment())


def test_reference_evidence_does_not_replace_a_per_run_check() -> None:
    result = envelope(
        resolved_request(),
        checks=(
            check(
                status="pass",
                scope="reference_validation",
                check_id="ch01.reference_note",
                mandatory=False,
            ),
        ),
    )
    with pytest.raises(ContractViolation, match="must be present and passed"):
        validate_result_envelope(result, experiment())


def test_failed_envelope_retains_failed_and_unexecuted_checks() -> None:
    checks = (
        check(status="fail", reason="synthetic output missing"),
        check(status="not_run", reason="execution was not started"),
    )
    result = envelope(
        resolved_request(),
        terminal_state="failed",
        outputs=(),
        checks=checks,
    )
    validate_result_envelope(result, experiment())
    restored = type(result).model_validate(parse_strict_json(canonical_json(result.model_dump(mode="json"))))
    assert [item.status for item in restored.checks] == ["fail", "not_run"]
    assert restored.checks[0].reason == "synthetic output missing"
    assert restored.outputs == ()


def test_missing_required_output_is_not_invented_as_zero() -> None:
    result = envelope(resolved_request(), outputs=(required_outputs()[1],))
    with pytest.raises(ContractViolation, match="kv_cache_bytes"):
        validate_result_envelope(result, experiment())
