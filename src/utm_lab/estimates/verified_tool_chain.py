"""Validation-gated mock chain for lookup, risk, and notification.

C10-A04 and Figure 10.2, p. 234, and C10-A09 with Code 10.4.py, p. 238, are
the public references. The permission gate, fixture selectors, and structured
trace are supplementary. Each run starts from the submitted fixtures only.
"""

import math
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
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import CHAIN_EXPERIMENT_ID

_ACCOUNT = "acct-7"
_PRIORITY = "high"
_THRESHOLD = 0.8
_LOOKUP_OK = "valid"
_LOOKUP_FAILED = "failed"
_LOOKUP_BLANK = "blank"
_LOOKUP_FIXTURES = (_LOOKUP_OK, _LOOKUP_FAILED, _LOOKUP_BLANK)
_RISK_THRESHOLD = "threshold"
_RISK_ABOVE = "above"
_RISK_FAILED = "failed"
_RISK_BOOLEAN = "boolean"
_RISK_STRING = "string"
_RISK_NAN = "nan_score"
_RISK_INF = "inf_score"
_RISK_LOW = "low"
_RISK_HIGH = "high"
_RISK_FIXTURES = (
    _RISK_THRESHOLD,
    _RISK_ABOVE,
    _RISK_FAILED,
    _RISK_BOOLEAN,
    _RISK_STRING,
    _RISK_NAN,
    _RISK_INF,
    _RISK_LOW,
    _RISK_HIGH,
)
_LOOKUP_STAGE = "lookup"
_RISK_STAGE = "risk"
_NOTIFY_STAGE = "notification"
_DISPATCHED = "dispatched"
_FAILED = "failed"
_DENIED = "denied"
_UNEXECUTED = "unexecuted"
_LOOKUP_OUTCOME = "lookup_failed"
_RISK_OUTCOME = "risk_failed"
_NONE = "no_notification"
_PERMISSION = "notification_denied"
_NOTIFIED = "mock_notified"
_NONE_REASON = "none"
_STATUS_FAILED = "status_failed"
_BLANK = "blank_account"
_BOOLEAN = "boolean_score"
_STRING = "string_score"
_NONFINITE = "nonfinite_score"
_RANGE = "score_out_of_range"
_PERMISSION_REASON = "permission"
_MAX_ID = 1000
_MAX_WORK = 9
_MAX_TRACE = 12
_MAX_SERIAL = 14
_TABLE_ROW_LIMIT = 64
_STAGE_CODES = {_LOOKUP_STAGE: 1, _RISK_STAGE: 2, _NOTIFY_STAGE: 3}
_STATUS_CODES = {_DISPATCHED: 1, _FAILED: 2, _DENIED: 3, _UNEXECUTED: 4}
_OUTCOME_CODES = {
    _LOOKUP_OUTCOME: 1,
    _RISK_OUTCOME: 2,
    _NONE: 3,
    _PERMISSION: 4,
    _NOTIFIED: 5,
}
_REASON_CODES = {
    _NONE_REASON: 0,
    _STATUS_FAILED: 1,
    _BLANK: 2,
    _BOOLEAN: 3,
    _STRING: 4,
    _NONFINITE: 5,
    _RANGE: 6,
    _PERMISSION_REASON: 7,
}
_SUPPLIED_KEYS = (
    "customer_id",
    "lookup_fixture",
    "risk_fixture",
    "allow_mock_notification",
)
_RECORDED_ASSUMPTIONS = (
    "C10-A04 and Figure 10.2 are page 234. C10-A09 and Code 10.4.py are page 238.",
    "The mock permission gate, fixture selectors, and structured trace are supplementary.",
    "Lookup runs once. Risk receives only a verified account id. Notification requires score > 0.8 and permission.",
    "Notification priority is high. Unexecuted stages have no observation.",
    "Outcome codes are 1 lookup_failed, 2 risk_failed, 3 no_notification, 4 notification_denied, 5 mock_notified.",
    (
        "Bounds: customer id 1 to 1000; work digits+lookup length at most 9; "
        "trace digits+risk length at most 12; serialized lookup length+risk length at most 14."
    ),
)


class ChainStage(BaseModel):
    """One stage after the gated workflow stops."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: StrictStr
    status: StrictStr
    reason: StrictStr
    observation: float | None = None


class VerifiedToolChainResult(BaseModel):
    """Stage trace, dispatch counts, and verified upstream evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    customer_id: StrictInt
    lookup_fixture: StrictStr
    risk_fixture: StrictStr
    allow_mock_notification: StrictBool
    stages: tuple[ChainStage, ...]
    lookup_dispatches: StrictInt
    risk_dispatches: StrictInt
    notification_dispatches: StrictInt
    verified_account: StrictStr | None = None
    verified_score: float | None = None
    risk_account: StrictStr | None = None
    notification_account: StrictStr | None = None
    notification_priority: StrictStr | None = None
    outcome: StrictStr
    mock_invocations: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_verified_tool_chain(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate selectors and resource bounds before any mock dispatch."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    customer_id = _customer_id(supplied)
    lookup_fixture = _selector(supplied, "lookup_fixture", _LOOKUP_FIXTURES)
    risk_fixture = _selector(supplied, "risk_fixture", _RISK_FIXTURES)
    permission = _permission(supplied)
    _resource_bounds(customer_id, lookup_fixture, risk_fixture)
    return _checked(
        experiment,
        {
            "customer_id": customer_id,
            "lookup_fixture": lookup_fixture,
            "risk_fixture": risk_fixture,
            "allow_mock_notification": permission,
        },
    )


def estimate_verified_tool_chain(
    raw: Mapping[str, Any] | None = None,
) -> VerifiedToolChainResult:
    """Run one fresh lookup, risk, and notification chain."""
    experiment = _descriptor()
    resolved = resolve_verified_tool_chain(experiment, {} if raw is None else raw)
    return _run(resolved)


def execute_lookup(customer_id: int, fixture: str) -> tuple[str, str]:
    """Return the selected lookup status and account text."""
    del customer_id
    if fixture == _LOOKUP_OK:
        return "ok", _ACCOUNT
    if fixture == _LOOKUP_BLANK:
        return "ok", ""
    return "failed", ""


def execute_risk(account_id: str, fixture: str) -> tuple[str, object]:
    """Return the selected risk status and raw score payload."""
    del account_id
    if fixture == _RISK_THRESHOLD:
        return "ok", 0.8
    if fixture == _RISK_ABOVE:
        return "ok", 0.8001
    if fixture == _RISK_BOOLEAN:
        return "ok", True
    if fixture == _RISK_STRING:
        return "ok", "0.5"
    if fixture == _RISK_NAN:
        return "ok", float("nan")
    if fixture == _RISK_INF:
        return "ok", float("inf")
    if fixture == _RISK_LOW:
        return "ok", -0.1
    if fixture == _RISK_HIGH:
        return "ok", 1.1
    return "failed", None


def execute_notification(account_id: str, priority: str) -> int:
    """Record one in-memory high-priority notification."""
    del account_id
    if priority != _PRIORITY:
        raise ContractViolation("OUTPUT_CONTRACT", "notification priority is not high")
    return 1


def _run(resolved: Mapping[str, Any]) -> VerifiedToolChainResult:
    customer_id = resolved["customer_id"]
    lookup_fixture = resolved["lookup_fixture"]
    risk_fixture = resolved["risk_fixture"]
    permission = resolved["allow_mock_notification"]
    status, account = execute_lookup(customer_id, lookup_fixture)
    lookup_reason = _lookup_reason(status, account)
    if lookup_reason != _NONE_REASON:
        return _finish(
            resolved,
            (
                _stage(_LOOKUP_STAGE, _FAILED, lookup_reason, None),
                _stage(_RISK_STAGE, _UNEXECUTED, _NONE_REASON, None),
                _stage(_NOTIFY_STAGE, _UNEXECUTED, _NONE_REASON, None),
            ),
            _LOOKUP_OUTCOME,
            None,
            None,
            None,
            None,
            None,
        )
    risk_status, raw_score = execute_risk(account, risk_fixture)
    risk_reason = _risk_reason(risk_status, raw_score)
    if risk_reason != _NONE_REASON:
        return _finish(
            resolved,
            (
                _stage(_LOOKUP_STAGE, _DISPATCHED, _NONE_REASON, None),
                _stage(_RISK_STAGE, _FAILED, risk_reason, None),
                _stage(_NOTIFY_STAGE, _UNEXECUTED, _NONE_REASON, None),
            ),
            _RISK_OUTCOME,
            account,
            None,
            account,
            None,
            None,
        )
    score = float(raw_score)
    if not score > _THRESHOLD:
        return _finish(
            resolved,
            (
                _stage(_LOOKUP_STAGE, _DISPATCHED, _NONE_REASON, None),
                _stage(_RISK_STAGE, _DISPATCHED, _NONE_REASON, score),
                _stage(_NOTIFY_STAGE, _UNEXECUTED, _NONE_REASON, None),
            ),
            _NONE,
            account,
            score,
            account,
            None,
            None,
        )
    if not permission:
        return _finish(
            resolved,
            (
                _stage(_LOOKUP_STAGE, _DISPATCHED, _NONE_REASON, None),
                _stage(_RISK_STAGE, _DISPATCHED, _NONE_REASON, score),
                _stage(_NOTIFY_STAGE, _DENIED, _PERMISSION_REASON, None),
            ),
            _PERMISSION,
            account,
            score,
            account,
            None,
            None,
        )
    observed = execute_notification(account, _PRIORITY)
    if observed != 1:
        raise ContractViolation("OUTPUT_CONTRACT", "the notification observation failed verification")
    return _finish(
        resolved,
        (
            _stage(_LOOKUP_STAGE, _DISPATCHED, _NONE_REASON, None),
            _stage(_RISK_STAGE, _DISPATCHED, _NONE_REASON, score),
            _stage(_NOTIFY_STAGE, _DISPATCHED, _NONE_REASON, float(observed)),
        ),
        _NOTIFIED,
        account,
        score,
        account,
        account,
        _PRIORITY,
    )


def _finish(
    resolved: Mapping[str, Any],
    stages: tuple[ChainStage, ...],
    outcome: str,
    account: str | None,
    score: float | None,
    risk_account: str | None,
    notification_account: str | None,
    priority: str | None,
) -> VerifiedToolChainResult:
    lookup_count = _count_status(stages, _LOOKUP_STAGE, _DISPATCHED, _FAILED)
    risk_count = _count_status(stages, _RISK_STAGE, _DISPATCHED, _FAILED)
    notification_count = _count_status(stages, _NOTIFY_STAGE, _DISPATCHED)
    return VerifiedToolChainResult(
        customer_id=resolved["customer_id"],
        lookup_fixture=resolved["lookup_fixture"],
        risk_fixture=resolved["risk_fixture"],
        allow_mock_notification=resolved["allow_mock_notification"],
        stages=stages,
        lookup_dispatches=lookup_count,
        risk_dispatches=risk_count,
        notification_dispatches=notification_count,
        verified_account=account,
        verified_score=score,
        risk_account=risk_account,
        notification_account=notification_account,
        notification_priority=priority,
        outcome=outcome,
        mock_invocations=lookup_count + risk_count + notification_count,
        outputs=_outputs(
            stages,
            lookup_count,
            risk_count,
            notification_count,
            score,
            outcome,
            account,
        ),
    )


def _count_status(stages: tuple[ChainStage, ...], stage: str, *statuses: str) -> int:
    return sum(1 for item in stages if item.stage == stage and item.status in statuses)


def _stage(stage: str, status: str, reason: str, observation: float | None) -> ChainStage:
    return ChainStage(stage=stage, status=status, reason=reason, observation=observation)


def _lookup_reason(status: str, account: str) -> str:
    if status != "ok":
        return _STATUS_FAILED
    if account == "":
        return _BLANK
    return _NONE_REASON


def _risk_reason(status: str, raw_score: object) -> str:
    if status != "ok":
        return _STATUS_FAILED
    if type(raw_score) is bool:
        return _BOOLEAN
    if type(raw_score) is str:
        return _STRING
    if type(raw_score) not in {int, float}:
        return _STRING
    if not math.isfinite(raw_score):
        return _NONFINITE
    if raw_score < 0 or raw_score > 1:
        return _RANGE
    return _NONE_REASON


def _resource_bounds(customer_id: int, lookup_fixture: str, risk_fixture: str) -> None:
    digits = len(str(customer_id))
    if digits + len(lookup_fixture) > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "chain work exceeds the declared bound")
    if digits + len(risk_fixture) > _MAX_TRACE:
        raise ContractViolation("INVALID_PARAMETER", "trace size exceeds the declared bound")
    if len(lookup_fixture) + len(risk_fixture) > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized chain output exceeds the declared bound",
        )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CHAIN_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged verified tool chain descriptor is missing")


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


def _customer_id(supplied: Mapping[str, Any]) -> int:
    if "customer_id" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "customer_id is required")
    value = supplied["customer_id"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "customer_id rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "customer_id requires an int")
    if value < 1:
        raise ContractViolation("INVALID_PARAMETER", "customer id must be positive")
    if value > _MAX_ID:
        raise ContractViolation("INVALID_PARAMETER", "customer id exceeds the declared bound")
    return value


def _selector(supplied: Mapping[str, Any], key: str, allowed: tuple[str, ...]) -> str:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not str or value not in allowed:
        label = "lookup" if key.startswith("lookup") else "risk"
        raise ContractViolation("INVALID_PARAMETER", f"{label} fixture is not an allowed selector")
    return value


def _permission(supplied: Mapping[str, Any]) -> bool:
    if "allow_mock_notification" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "allow_mock_notification is required")
    value = supplied["allow_mock_notification"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "allow_mock_notification rejects explicit null")
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", "allow_mock_notification requires a bool")
    return value


def _outputs(
    stages: tuple[ChainStage, ...],
    lookup_count: int,
    risk_count: int,
    notification_count: int,
    score: float | None,
    outcome: str,
    account: str | None,
) -> tuple[OutputValue, ...]:
    outputs: list[OutputValue] = [
        _table(stages),
        _count("lookup_dispatches", lookup_count),
        _count("risk_dispatches", risk_count),
        _count("notification_dispatches", notification_count),
        _count("outcome", _OUTCOME_CODES[outcome]),
        _count("account_bound", 1 if account == _ACCOUNT else 0),
    ]
    if score is not None:
        outputs.append(
            OutputValue(
                output_id="verified_score",
                scalar=ScalarValue(state="finite", value=score, unit="1"),
            )
        )
    return tuple(outputs)


def _table(stages: tuple[ChainStage, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=_STAGE_CODES[stage.stage], unit="count"),
            ScalarValue(state="finite", value=_STATUS_CODES[stage.status], unit="count"),
            ScalarValue(state="finite", value=_REASON_CODES[stage.reason], unit="count"),
            _observation_cell(stage.observation),
        )
        for stage in stages
    )
    column_ids = ("stage", "status", "reason", "observation")
    value_types = ("int", "int", "int", "tagged_scalar")
    return OutputValue(
        output_id="trace",
        table=TablePayload(
            column_ids=column_ids,
            columns=tuple(
                ColumnSpec(column_id=column_id, value_type=value_type, unit=None)  # type: ignore[arg-type]
                for column_id, value_type in zip(column_ids, value_types, strict=True)
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )


def _observation_cell(observation: float | None) -> ScalarValue:
    if observation is None:
        return ScalarValue(state="unavailable", reason_code="not_observed", unit="1")
    if type(observation) is int or observation.is_integer():
        return ScalarValue(state="finite", value=int(observation), unit="1")
    return ScalarValue(state="finite", value=observation, unit="1")


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
