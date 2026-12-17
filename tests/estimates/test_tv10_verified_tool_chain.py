"""Independent fixtures for the validation-gated mock tool chain."""

import json
import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import verified_tool_chain as chain
from utm_lab.estimates.verified_tool_chain import estimate_verified_tool_chain

_ACCOUNT = "acct-7"


def _raw(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "customer_id": 1,
        "lookup_fixture": "valid",
        "risk_fixture": "above",
        "allow_mock_notification": True,
    }
    values.update(overrides)
    return values


def _counts(result: object) -> tuple[int, int, int]:
    return (
        result.lookup_dispatches,  # type: ignore[attr-defined]
        result.risk_dispatches,  # type: ignore[attr-defined]
        result.notification_dispatches,  # type: ignore[attr-defined]
    )


def test_threshold_boundary_and_permission_gate() -> None:
    at_threshold = estimate_verified_tool_chain(
        _raw(risk_fixture="threshold", allow_mock_notification=True)
    )
    assert at_threshold.outcome == "no_notification"
    assert at_threshold.verified_score == 0.8
    assert _counts(at_threshold) == (1, 1, 0)
    assert at_threshold.stages[2].status == "unexecuted"
    assert at_threshold.stages[2].observation is None
    notified = estimate_verified_tool_chain(_raw(risk_fixture="above"))
    assert notified.outcome == "mock_notified"
    assert notified.verified_score == 0.8001
    assert _counts(notified) == (1, 1, 1)
    assert notified.verified_account == _ACCOUNT
    assert notified.risk_account == _ACCOUNT
    assert notified.notification_account == _ACCOUNT
    assert notified.notification_priority == "high"
    assert notified.stages[2].observation == 1
    denied = estimate_verified_tool_chain(_raw(allow_mock_notification=False))
    assert denied.outcome == "notification_denied"
    assert _counts(denied) == (1, 1, 0)
    assert denied.stages[2].status == "denied"
    assert denied.stages[2].observation is None
    assert denied.notification_account is None


def test_failed_lookup_and_blank_account_stop_before_risk(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(chain, "execute_risk", lambda *_args: calls.append("risk"))
    monkeypatch.setattr(chain, "execute_notification", lambda *_args: calls.append("notify"))
    failed = estimate_verified_tool_chain(_raw(lookup_fixture="failed"))
    blank = estimate_verified_tool_chain(_raw(lookup_fixture="blank"))
    assert failed.outcome == "lookup_failed"
    assert blank.outcome == "lookup_failed"
    assert _counts(failed) == (1, 0, 0)
    assert _counts(blank) == (1, 0, 0)
    assert failed.verified_account is None
    assert failed.stages[1].status == "unexecuted"
    assert failed.stages[1].observation is None
    assert calls == []


def test_invalid_risk_scores_stop_before_notification() -> None:
    reasons = {
        "failed": "status_failed",
        "boolean": "boolean_score",
        "string": "string_score",
        "nan_score": "nonfinite_score",
        "inf_score": "nonfinite_score",
        "low": "score_out_of_range",
        "high": "score_out_of_range",
    }
    for fixture, reason in reasons.items():
        result = estimate_verified_tool_chain(_raw(risk_fixture=fixture))
        assert result.outcome == "risk_failed"
        assert _counts(result) == (1, 1, 0)
        assert result.stages[1].reason == reason
        assert result.stages[1].observation is None
        assert result.verified_score is None
        assert result.stages[2].status == "unexecuted"
        assert result.stages[2].observation is None
        exported = json.dumps(result.model_dump(mode="json"))
        payload = json.loads(exported)
        assert "NaN" not in exported and "Infinity" not in exported
        _assert_finite(payload)


def test_verified_account_and_priority_are_passed_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}
    original_lookup = chain.execute_lookup
    original_risk = chain.execute_risk
    original_notification = chain.execute_notification

    def lookup(customer_id: int, fixture: str) -> tuple[str, str]:
        seen["lookup"] = (customer_id, fixture)
        return original_lookup(customer_id, fixture)

    def risk(account_id: str, fixture: str) -> tuple[str, object]:
        seen["risk"] = (account_id, fixture)
        return original_risk(account_id, fixture)

    def notification(account_id: str, priority: str) -> int:
        seen["notification"] = (account_id, priority)
        return original_notification(account_id, priority)

    monkeypatch.setattr(chain, "execute_lookup", lookup)
    monkeypatch.setattr(chain, "execute_risk", risk)
    monkeypatch.setattr(chain, "execute_notification", notification)
    first = estimate_verified_tool_chain(_raw(customer_id=7))
    second = estimate_verified_tool_chain(_raw(customer_id=7))
    assert seen == {
        "lookup": (7, "valid"),
        "risk": (_ACCOUNT, "above"),
        "notification": (_ACCOUNT, "high"),
    }
    assert first == second
    assert first.stages[0].stage == "lookup"
    assert first.stages[1].stage == "risk"
    assert first.stages[2].stage == "notification"


def test_preflight_rejects_malformed_and_oversized_requests_before_mocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    original_lookup = chain.execute_lookup
    monkeypatch.setattr(chain, "execute_lookup", lambda *_args: calls.append("lookup"))
    rejected = (
        _raw(customer_id=0),
        _raw(customer_id=-1),
        _raw(customer_id=True),
        _raw(customer_id=1.5),
        _raw(customer_id=None),
        _raw(lookup_fixture=None),
        _raw(lookup_fixture="ok"),
        _raw(risk_fixture="medium"),
        _raw(allow_mock_notification=1),
        _raw(allow_mock_notification="true"),
        _raw(customer_id=1001),
        _raw(customer_id=1000, lookup_fixture="failed", risk_fixture="above"),
        _raw(customer_id=1000, risk_fixture="threshold"),
        _raw(customer_id=100, lookup_fixture="failed", risk_fixture="threshold"),
        {**_raw(), "retry": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_verified_tool_chain(values)
        assert calls == []
    monkeypatch.setattr(chain, "execute_lookup", original_lookup)
    accepted = estimate_verified_tool_chain(
        _raw(customer_id=1000, lookup_fixture="valid", risk_fixture="above")
    )
    traced = estimate_verified_tool_chain(
        _raw(customer_id=100, lookup_fixture="valid", risk_fixture="threshold")
    )
    assert accepted.outcome == "mock_notified"
    assert traced.outcome == "no_notification"


def _assert_finite(value: object) -> None:
    if isinstance(value, float):
        assert math.isfinite(value)
    elif isinstance(value, dict):
        for item in value.values():
            _assert_finite(item)
    elif isinstance(value, list):
        for item in value:
            _assert_finite(item)
