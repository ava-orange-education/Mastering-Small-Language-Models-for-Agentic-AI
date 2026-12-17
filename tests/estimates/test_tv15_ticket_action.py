"""Independent fixtures for the synthetic ticket-action review gate."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import ticket_action_review_gate as gate
from utm_lab.estimates.ticket_action_review_gate import estimate_ticket_action


def test_role_policy_review_binding_and_unknown_ticket() -> None:
    eligible = estimate_ticket_action(_request("viewer", "none", "T-1", "classify", "low", False))
    assert eligible.decision == "eligible"
    assert eligible.decision_code == 1
    assert eligible.review_required is False
    assert eligible.evidence == "eligible"
    denied = estimate_ticket_action(_request("viewer", "none", "T-1", "close", "medium", False))
    assert denied.decision == "policy_denied"
    assert denied.decision_code == 2
    assert denied.evidence == "policy_denied"
    pending = estimate_ticket_action(
        _request("operator", "none", "T-1", "close", "medium", False)
    )
    assert pending.decision == "review_required"
    assert pending.decision_code == 4
    assert pending.review_required is True
    approved = estimate_ticket_action(
        _request("operator", "approved", "T-1", "close", "medium", False)
    )
    assert approved.decision == "eligible"
    assert approved.decision_code == 1
    high = estimate_ticket_action(
        _request("operator", "approved", "T-1", "close", "high", False)
    )
    assert high.decision == "review_required"
    unknown = estimate_ticket_action(
        _request("operator", "none", "T-2", "classify", "low", False)
    )
    assert unknown.decision == "unknown_ticket"
    assert unknown.decision_code == 3
    flagged = estimate_ticket_action(
        _request("operator", "none", "T-1", "classify", "low", True)
    )
    assert flagged.decision == "review_required"
    exact = estimate_ticket_action(
        _request("operator", "none", " T-1", "classify", "low", False)
    )
    assert exact.decision == "unknown_ticket"
    flagged_unknown = estimate_ticket_action(
        _request("operator", "approved", "T-9", "classify", "low", True)
    )
    assert flagged_unknown.decision == "unknown_ticket"
    denied_unknown = estimate_ticket_action(
        _request("viewer", "approved", "T-9", "close", "medium", False)
    )
    assert denied_unknown.decision == "policy_denied"


def test_schema_failures_stop_before_the_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _request("viewer", "none", "T-1", "classify", "low", False),
        _request("operator", "none", "A" * 64, "escalate", "high", False),
        _request("operator", "approved", "T-1", "close", "medium", True),
        {
            "role": "viewer",
            "review": "none",
            "ticket_id": "T-1",
            "action": "classify",
            "priority": "low",
            "requires_human_review": False,
            "proposal_count": 1,
        },
    )
    for values in admitted:
        estimate_ticket_action(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("ticket decision ran")

    monkeypatch.setattr(gate, "evaluate_ticket_action", _blocked)
    rejected = (
        _request("viewer", "none", "", "classify", "low", False),
        _request("viewer", "none", "A" * 65, "classify", "low", False),
        _request("viewer", "none", " ", "classify", "low", False),
        _request("viewer", "none", "T\n1", "classify", "low", False),
        _request("viewer", "none", "T\x001", "classify", "low", False),
        _request("viewer", "none", "T\x7f1", "classify", "low", False),
        _request("viewer", "none", "T-1", "delete", "low", False),
        _request("viewer", "none", "T-1", "classify", "urgent", False),
        _request("admin", "none", "T-1", "classify", "low", False),
        _request("viewer", "signed", "T-1", "classify", "low", False),
        _request("viewer", "none", "T-1", "classify", "low", 0),
        _request("viewer", "none", "T-1", "classify", "low", "false"),
        _request(" viewer", "none", "T-1", "classify", "low", False),
        {"role": "viewer", "review": "none", "proposal": ["T-1", "classify", "low", False]},
        {
            "role": "viewer",
            "review": "none",
            "proposal": {"ticket_id": "T-1", "action": "classify", "priority": "low"},
        },
        {
            "role": "viewer",
            "review": "none",
            "proposal": {
                "ticket_id": "T-1",
                "action": "classify",
                "priority": "low",
                "requires_human_review": False,
                "note": "extra",
            },
        },
        {**_request("viewer", "none", "T-1", "classify", "low", False), "note": 1},
        {
            **_request("viewer", "none", "T-1", "classify", "low", False),
            "ticket_id": "T-1",
        },
        {**_request("viewer", "none", "T-1", "classify", "low", False), "proposal_count": 2},
        {"role": "viewer", "review": "none"},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_ticket_action(values)
    assert calls == []


def _request(
    role: object,
    review: object,
    ticket_id: object,
    action: object,
    priority: object,
    flag: object,
) -> dict[str, object]:
    return {
        "role": role,
        "review": review,
        "proposal": {
            "ticket_id": ticket_id,
            "action": action,
            "priority": priority,
            "requires_human_review": flag,
        },
    }
