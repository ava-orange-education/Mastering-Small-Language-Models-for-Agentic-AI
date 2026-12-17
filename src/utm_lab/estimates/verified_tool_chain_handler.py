"""Thin Mode A handler for the validation-gated mock tool chain."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import CHAIN_EXPERIMENT_ID
from utm_lab.estimates.verified_tool_chain import (
    _ACCOUNT,
    _DENIED,
    _DISPATCHED,
    _FAILED,
    _LOOKUP_OUTCOME,
    _LOOKUP_STAGE,
    _NONE,
    _NONE_REASON,
    _NOTIFIED,
    _NOTIFY_STAGE,
    _OUTCOME_CODES,
    _PERMISSION,
    _PRIORITY,
    _REASON_CODES,
    _RISK_OUTCOME,
    _RISK_STAGE,
    _STAGE_CODES,
    _STATUS_CODES,
    _THRESHOLD,
    _UNEXECUTED,
    VerifiedToolChainResult,
    estimate_verified_tool_chain,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "trace",
    "lookup_dispatches",
    "risk_dispatches",
    "notification_dispatches",
    "outcome",
    "account_bound",
)
_SUMMARY = (
    "stage order, validation gating, account binding, strict threshold behavior, "
    "permission enforcement, actual dispatch counts, and outcome consistency hold"
)


class VerifiedToolChainHandler:
    """Run one gated mock chain and check the stage evidence."""

    def __init__(self) -> None:
        self.calls = 0
        self.mock_calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_verified_tool_chain(context.resolved_request.parameters)
        self.mock_calls += estimate.mock_invocations
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: VerifiedToolChainResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != CHAIN_EXPERIMENT_ID:
            continue
        for declared in experiment.relevant_checks:
            if declared.scope != "per_run" or not declared.mandatory:
                continue
            evidence.append(
                CheckEvidence(
                    check_id=declared.check_id,
                    revision=declared.revision,
                    scope=declared.scope,
                    status="pass" if complete else "fail",
                    mandatory=True,
                    expected_summary=_SUMMARY,
                    actual_summary=_SUMMARY if complete else "the chain outputs failed validation",
                    reason=None if complete else "the chain outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: VerifiedToolChainResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.outcome not in _OUTCOME_CODES:
        return False
    if tuple(stage.stage for stage in estimate.stages) != (
        _LOOKUP_STAGE,
        _RISK_STAGE,
        _NOTIFY_STAGE,
    ):
        return False
    if estimate.mock_invocations != (
        estimate.lookup_dispatches + estimate.risk_dispatches + estimate.notification_dispatches
    ):
        return False
    if not _gates(estimate):
        return False
    return _outputs_match(estimate)


def _gates(estimate: VerifiedToolChainResult) -> bool:
    lookup, risk, notification = estimate.stages
    if estimate.lookup_dispatches != 1 or lookup.status != _FAILED and lookup.status != _DISPATCHED:
        return False
    if lookup.status == _FAILED:
        return (
            estimate.outcome == _LOOKUP_OUTCOME
            and estimate.verified_account is None
            and estimate.verified_score is None
            and risk.status == _UNEXECUTED
            and notification.status == _UNEXECUTED
            and estimate.risk_dispatches == 0
            and estimate.notification_dispatches == 0
            and _quiet(risk)
            and _quiet(notification)
        )
    if estimate.verified_account != _ACCOUNT or estimate.risk_account != _ACCOUNT:
        return False
    if risk.status == _FAILED:
        return (
            estimate.outcome == _RISK_OUTCOME
            and estimate.verified_score is None
            and notification.status == _UNEXECUTED
            and estimate.risk_dispatches == 1
            and estimate.notification_dispatches == 0
            and risk.observation is None
            and _quiet(notification)
        )
    if not _finite_unit_score(estimate.verified_score) or risk.observation != estimate.verified_score:
        return False
    if estimate.risk_dispatches != 1:
        return False
    if not estimate.verified_score > _THRESHOLD:
        return (
            estimate.outcome == _NONE
            and notification.status == _UNEXECUTED
            and estimate.notification_dispatches == 0
            and _quiet(notification)
        )
    if not estimate.allow_mock_notification:
        return (
            estimate.outcome == _PERMISSION
            and notification.status == _DENIED
            and estimate.notification_dispatches == 0
            and notification.observation is None
            and estimate.notification_account is None
        )
    return (
        estimate.outcome == _NOTIFIED
        and notification.status == _DISPATCHED
        and estimate.notification_dispatches == 1
        and estimate.notification_account == _ACCOUNT
        and estimate.notification_priority == _PRIORITY
        and notification.observation == 1
    )


def _quiet(stage: object) -> bool:
    return stage.status == _UNEXECUTED and stage.observation is None and stage.reason == _NONE_REASON


def _finite_unit_score(score: float | None) -> bool:
    return (
        type(score) is float
        and math.isfinite(score)
        and 0.0 <= score <= 1.0
    )


def _outputs_match(estimate: VerifiedToolChainResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    table = outputs["trace"].table
    if table is None or len(table.rows) != 3:
        return False
    for row, stage in zip(table.rows, estimate.stages, strict=True):
        expected = (
            _STAGE_CODES[stage.stage],
            _STATUS_CODES[stage.status],
            _REASON_CODES[stage.reason],
        )
        if any(
            cell.state != "finite" or cell.value != value
            for cell, value in zip(row[:3], expected, strict=True)
        ):
            return False
        if not _observation_matches(row[3], stage.observation):
            return False
    matched = (
        _scalar(outputs["lookup_dispatches"].scalar, estimate.lookup_dispatches)
        and _scalar(outputs["risk_dispatches"].scalar, estimate.risk_dispatches)
        and _scalar(outputs["notification_dispatches"].scalar, estimate.notification_dispatches)
        and _scalar(outputs["outcome"].scalar, _OUTCOME_CODES[estimate.outcome])
        and _scalar(outputs["account_bound"].scalar, 1 if estimate.verified_account == _ACCOUNT else 0)
    )
    if not matched:
        return False
    score = outputs.get("verified_score")
    if estimate.verified_score is None:
        return score is None
    return (
        score is not None
        and score.scalar is not None
        and score.scalar.state == "finite"
        and score.scalar.value == estimate.verified_score
    )


def _observation_matches(cell: object, observation: float | None) -> bool:
    if observation is None:
        return cell.state == "unavailable" and cell.value is None
    if type(observation) is float and observation.is_integer():
        return cell.state == "finite" and cell.value == int(observation)
    return cell.state == "finite" and cell.value == observation


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
