"""Synthetic ticket-action review over one fixed ticket and role policy.

C15-A07 and Code 15.1.py, p. 359, define the proposal schema. C15-A04,
pp. 352-355, separates policy from approval. The fixed ticket, role policy,
bound review fixture, and outcome codes are supplementary. No ticket system,
identity provider, or approval service is used.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.text import assert_public_text
from utm_lab.contracts.units import TICKET_EXPERIMENT_ID

_ROLE = "role"
_REVIEW = "review"
_TICKET = "ticket_id"
_ACTION = "action"
_PRIORITY = "priority"
_FLAG = "requires_human_review"
_COUNT = "proposal_count"
_PROPOSAL = "proposal"
_PROPOSAL_KEYS = (_TICKET, _ACTION, _PRIORITY, _FLAG)
_FIELDS = (_ROLE, _REVIEW, *_PROPOSAL_KEYS, _COUNT)
_ROLES = frozenset({"viewer", "operator"})
_REVIEWS = frozenset({"none", "approved"})
_ACTIONS = frozenset({"classify", "escalate", "close"})
_PRIORITIES = frozenset({"low", "medium", "high"})
_PERMITTED = {
    "viewer": frozenset({"classify"}),
    "operator": frozenset({"classify", "escalate", "close"}),
}
_KNOWN_TICKET = "T-1"
_ID_MAX = 64
_ELIGIBLE = "eligible"
_DENIED = "policy_denied"
_UNKNOWN = "unknown_ticket"
_REVIEW_REQUIRED = "review_required"
_DECISION_CODE = {_ELIGIBLE: 1, _DENIED: 2, _UNKNOWN: 3, _REVIEW_REQUIRED: 4}


class TicketActionReview(BaseModel):
    """One synthetic decision and its outcome code."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: StrictStr
    decision_code: StrictInt
    review_required: StrictBool
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_ticket_action(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the selectors and the proposal schema before a lease."""
    unknown = set(supplied) - set(_FIELDS) - {_PROPOSAL}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    nested = _PROPOSAL in supplied
    flat = any(key in supplied for key in _PROPOSAL_KEYS)
    if nested and flat:
        raise ContractViolation("INVALID_PARAMETER", "request mixes proposal forms")
    fields = _proposal(supplied[_PROPOSAL]) if nested else _flat_proposal(supplied, flat)
    role = _choice(supplied, _ROLE, _ROLES)
    review = _choice(supplied, _REVIEW, _REVIEWS)
    _declared_count(supplied)
    return _checked(
        experiment,
        {
            _ROLE: role,
            _REVIEW: review,
            _TICKET: fields[0],
            _ACTION: fields[1],
            _PRIORITY: fields[2],
            _FLAG: fields[3],
            _COUNT: 1,
        },
    )


def estimate_ticket_action(raw: Mapping[str, Any] | None = None) -> TicketActionReview:
    """Resolve one supplied proposal, then decide it."""
    experiment = _descriptor()
    resolved = resolve_ticket_action(experiment, {} if raw is None else raw)
    return evaluate_ticket_action(resolved)


def evaluate_ticket_action(resolved: Mapping[str, Any]) -> TicketActionReview:
    """Decide a proposal that has already passed validation."""
    role = resolved[_ROLE]
    review = resolved[_REVIEW]
    ticket_id = resolved[_TICKET]
    action = resolved[_ACTION]
    priority = resolved[_PRIORITY]
    flag = resolved[_FLAG]
    needs_review = action == "close" or flag is True
    if action not in _PERMITTED[role]:
        decision = _DENIED
    elif ticket_id != _KNOWN_TICKET:
        decision = _UNKNOWN
    elif needs_review and not _binding_matches(role, ticket_id, action, priority, review):
        decision = _REVIEW_REQUIRED
    else:
        decision = _ELIGIBLE
    code = _DECISION_CODE[decision]
    return TicketActionReview(
        decision=decision,
        decision_code=code,
        review_required=needs_review,
        evidence=decision,
        outputs=(
            OutputValue(
                output_id="decision",
                scalar=ScalarValue(state="finite", value=code, unit="count"),
            ),
        ),
    )


def _binding_matches(
    role: str,
    ticket_id: str,
    action: str,
    priority: str,
    review: str,
) -> bool:
    return (
        role == "operator"
        and ticket_id == _KNOWN_TICKET
        and action == "close"
        and priority == "medium"
        and review == "approved"
    )


def _proposal(value: Any) -> tuple[str, str, str, bool]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "proposal rejects explicit null")
    if not isinstance(value, Mapping):
        raise ContractViolation("INVALID_PARAMETER", "proposal requires an object")
    unknown = set(value) - set(_PROPOSAL_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "proposal contains an unknown key")
    return _read_fields(value, "proposal.")


def _flat_proposal(supplied: Mapping[str, Any], present: bool) -> tuple[str, str, str, bool]:
    if not present:
        raise ContractViolation("INVALID_PARAMETER", "proposal is required")
    return _read_fields(supplied, "")


def _read_fields(source: Mapping[str, Any], prefix: str) -> tuple[str, str, str, bool]:
    return (
        _ticket_id(_required(source, _TICKET, prefix)),
        _member(_required(source, _ACTION, prefix), _ACTION, _ACTIONS),
        _member(_required(source, _PRIORITY, prefix), _PRIORITY, _PRIORITIES),
        _flag(_required(source, _FLAG, prefix)),
    )


def _required(source: Mapping[str, Any], key: str, prefix: str) -> Any:
    if key not in source:
        raise ContractViolation("INVALID_PARAMETER", f"{prefix}{key} is required")
    return source[key]


def _ticket_id(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "ticket_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "ticket_id requires a string")
    if not 1 <= len(value) <= _ID_MAX:
        raise ContractViolation("INVALID_PARAMETER", "ticket_id must be 1 to 64 characters")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ContractViolation("INVALID_PARAMETER", "ticket_id rejects control characters")
    if value.isspace():
        raise ContractViolation("INVALID_PARAMETER", "ticket_id rejects whitespace")
    try:
        assert_public_text(value, "ticket_id")
    except ValueError as caught:
        raise ContractViolation("INVALID_PARAMETER", "ticket_id rejects private paths") from caught
    return value


def _member(value: Any, key: str, allowed: frozenset[str]) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not str or value not in allowed:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the declared set")
    return value


def _flag(value: Any) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "requires_human_review rejects explicit null")
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", "requires_human_review requires a bool")
    return value


def _choice(supplied: Mapping[str, Any], key: str, allowed: frozenset[str]) -> str:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    return _member(supplied[key], key, allowed)


def _declared_count(supplied: Mapping[str, Any]) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "proposal_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "proposal_count requires an int")
    if value != 1:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "proposal_count does not match the supplied proposal",
        )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == TICKET_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged ticket action descriptor is missing")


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
