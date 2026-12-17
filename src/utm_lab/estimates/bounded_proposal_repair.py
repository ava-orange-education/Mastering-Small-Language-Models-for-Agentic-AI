"""Bounded repair of a discount proposal against a fixed script.

C09-M07, Chapter 9 section 5, p. 222, and C09-A03, pp. 215-218, are the public
references. Scripted proposals, fixed repair-budget charges, and termination
precedence are supplementary. Each candidate is checked by the accepted
half-up discount verifier. Arithmetic stays in exact integers.
"""

from collections.abc import Mapping, Sequence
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
from utm_lab.contracts.units import DISCOUNT_EXPERIMENT_ID, REPAIR_EXPERIMENT_ID
from utm_lab.estimates.discount_proposal_verification import (
    estimate_discount_proposal,
    resolve_discount_proposal,
)

_MAX_SCRIPT = 4
_MAX_REVISIONS = 3
_MAX_BUDGET = 3
_MAX_WORK = 8
_MAX_TRACE = 16
_MAX_SERIAL = 21
_TABLE_ROW_LIMIT = 64
_GOAL = "goal_verified"
_REVISION_LIMIT = "revision_limit"
_BUDGET_EXHAUSTED = "budget_exhausted"
_SCRIPT_EXHAUSTED = "script_exhausted"
_STOP_CODES = {
    _GOAL: 1,
    _REVISION_LIMIT: 2,
    _BUDGET_EXHAUSTED: 3,
    _SCRIPT_EXHAUSTED: 4,
}
_SUPPLIED_KEYS = (
    "base_cents",
    "discount_bps",
    "initial_proposed_cents",
    "revisions",
    "max_revisions",
    "repair_budget",
    "script_count",
)
_RECORDED_ASSUMPTIONS = (
    "C09-M07, Chapter 9 section 5, is page 222. C09-A03 is pages 215-218.",
    (
        "Scripted proposals, fixed repair-budget charges, and termination "
        "precedence are supplementary policies."
    ),
    "Verification reuses the exact half-up discount check from the accepted discount experiment.",
    (
        "The initial proposal is validated once at zero repair cost. "
        "Each consumed revision costs one budget unit."
    ),
    "After a mismatch the guards are revision_limit, then budget_exhausted, then script_exhausted.",
    "The first verified candidate stops the repair, including on an exact revision or budget boundary.",
    "An unverified workflow remains a successful diagnostic. Accepted price is present only after verification.",
    "Stop codes are 1 goal_verified, 2 revision_limit, 3 budget_exhausted, 4 script_exhausted.",
    (
        "Bounds: base 15000; proposed 25000; discount 0 to 10000; script 4; "
        "revisions 3; budget 3; work script+revisions+budget at most 8; "
        "trace 4*script+revisions+budget at most 16; "
        "serialized 5*script+2*revisions+budget at most 21."
    ),
)


class RepairAttempt(BaseModel):
    """One validation and the repair budget left after it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempt: StrictInt
    proposed_cents: StrictInt
    signed_difference: StrictInt
    verified: StrictBool
    consumed: StrictInt
    remaining_budget: StrictInt


class BoundedProposalRepairResult(BaseModel):
    """Validation trace, repair accounting, and the first accepted price."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_cents: StrictInt
    discount_bps: StrictInt
    initial_proposed_cents: StrictInt
    revisions: tuple[int, ...]
    max_revisions: StrictInt
    repair_budget: StrictInt
    expected_final_cents: StrictInt
    trace: tuple[RepairAttempt, ...]
    validation_count: StrictInt
    revisions_used: StrictInt
    remaining_budget: StrictInt
    goal_verified: StrictBool
    stop_reason: StrictStr
    accepted_price: StrictInt | None = None
    verification_count: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_bounded_proposal_repair(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every proposal, including revisions the repair will not consume."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    base = _whole(supplied, "base_cents")
    discount = _whole(supplied, "discount_bps")
    initial = _whole(supplied, "initial_proposed_cents")
    revisions = _revisions(supplied)
    _declared_count(supplied, len(revisions))
    max_revisions = _limit(
        supplied,
        "max_revisions",
        _MAX_REVISIONS,
        "revision count exceeds the declared bound",
    )
    budget = _limit(
        supplied,
        "repair_budget",
        _MAX_BUDGET,
        "repair budget exceeds the declared bound",
    )
    discount_experiment = _discount_descriptor()
    _screen(discount_experiment, base, discount, initial)
    for proposed in revisions:
        _screen(discount_experiment, base, discount, proposed)
    _resource_bounds(len(revisions), max_revisions, budget)
    return _checked(
        experiment,
        {
            "base_cents": base,
            "discount_bps": discount,
            "initial_proposed_cents": initial,
            "revisions": revisions,
            "max_revisions": max_revisions,
            "repair_budget": budget,
            "script_count": len(revisions),
        },
    )


def estimate_bounded_proposal_repair(
    raw: Mapping[str, Any] | None = None,
) -> BoundedProposalRepairResult:
    """Validate one repair request, then check candidates until a guard stops it."""
    experiment = _descriptor()
    resolved = resolve_bounded_proposal_repair(experiment, {} if raw is None else raw)
    return _simulate(resolved)


def _simulate(resolved: Mapping[str, Any]) -> BoundedProposalRepairResult:
    base = resolved["base_cents"]
    discount = resolved["discount_bps"]
    initial = resolved["initial_proposed_cents"]
    revisions = tuple(resolved["revisions"])
    max_revisions = resolved["max_revisions"]
    budget = resolved["repair_budget"]
    trace: list[RepairAttempt] = []
    expected = _validate(trace, base, discount, initial, 0, budget)
    if trace[-1].verified:
        return _result(
            resolved,
            expected,
            trace,
            0,
            budget,
            True,
            _GOAL,
            initial,
        )
    used = 0
    remaining = budget
    cursor = 0
    while True:
        if used >= max_revisions:
            return _result(resolved, expected, trace, used, remaining, False, _REVISION_LIMIT, None)
        if remaining == 0:
            return _result(
                resolved,
                expected,
                trace,
                used,
                remaining,
                False,
                _BUDGET_EXHAUSTED,
                None,
            )
        if cursor >= len(revisions):
            return _result(
                resolved,
                expected,
                trace,
                used,
                remaining,
                False,
                _SCRIPT_EXHAUSTED,
                None,
            )
        proposed = revisions[cursor]
        cursor += 1
        used += 1
        remaining -= 1
        _validate(trace, base, discount, proposed, 1, remaining)
        if trace[-1].verified:
            return _result(resolved, expected, trace, used, remaining, True, _GOAL, proposed)


def _validate(
    trace: list[RepairAttempt],
    base: int,
    discount: int,
    proposed: int,
    consumed: int,
    remaining: int,
) -> int:
    checked = estimate_discount_proposal(
        {
            "base_cents": base,
            "discount_bps": discount,
            "proposed_final_cents": proposed,
        }
    )
    trace.append(
        RepairAttempt(
            attempt=len(trace) + 1,
            proposed_cents=proposed,
            signed_difference=checked.signed_difference,
            verified=checked.matches,
            consumed=consumed,
            remaining_budget=remaining,
        )
    )
    return checked.expected_final_cents


def _result(
    resolved: Mapping[str, Any],
    expected: int,
    trace: Sequence[RepairAttempt],
    used: int,
    remaining: int,
    goal_verified: bool,
    stop_reason: str,
    accepted: int | None,
) -> BoundedProposalRepairResult:
    attempts = tuple(trace)
    return BoundedProposalRepairResult(
        base_cents=resolved["base_cents"],
        discount_bps=resolved["discount_bps"],
        initial_proposed_cents=resolved["initial_proposed_cents"],
        revisions=tuple(resolved["revisions"]),
        max_revisions=resolved["max_revisions"],
        repair_budget=resolved["repair_budget"],
        expected_final_cents=expected,
        trace=attempts,
        validation_count=len(attempts),
        revisions_used=used,
        remaining_budget=remaining,
        goal_verified=goal_verified,
        stop_reason=stop_reason,
        accepted_price=accepted,
        verification_count=len(attempts),
        outputs=_outputs(expected, attempts, used, remaining, goal_verified, stop_reason, accepted),
    )


def _screen(experiment: ExperimentDescriptor, base: int, discount: int, proposed: int) -> None:
    resolve_discount_proposal(
        experiment,
        {
            "base_cents": base,
            "discount_bps": discount,
            "proposed_final_cents": proposed,
        },
    )


def _resource_bounds(script: int, max_revisions: int, budget: int) -> None:
    if script + max_revisions + budget > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "repair work exceeds the declared bound")
    if 4 * script + max_revisions + budget > _MAX_TRACE:
        raise ContractViolation("INVALID_PARAMETER", "trace size exceeds the declared bound")
    if 5 * script + 2 * max_revisions + budget > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized repair output exceeds the declared bound",
        )


def _descriptor() -> ExperimentDescriptor:
    return _find(REPAIR_EXPERIMENT_ID, "packaged proposal repair descriptor is missing")


def _discount_descriptor() -> ExperimentDescriptor:
    return _find(DISCOUNT_EXPERIMENT_ID, "packaged discount proposal descriptor is missing")


def _find(experiment_id: str, missing: str) -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == experiment_id:
            return experiment
    raise LookupError(missing)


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


def _revisions(supplied: Mapping[str, Any]) -> tuple[int, ...]:
    if "revisions" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "revisions is required")
    value = supplied["revisions"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "revisions rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "revisions requires a list")
    if len(value) > _MAX_SCRIPT:
        raise ContractViolation("INVALID_PARAMETER", "script length exceeds the declared bound")
    parsed: list[int] = []
    for item in value:
        if item is None:
            raise ContractViolation("INVALID_PARAMETER", "revisions rejects explicit null")
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "revisions require an int")
        if item < 0:
            raise ContractViolation("INVALID_PARAMETER", "revisions rejects a negative value")
        parsed.append(item)
    return tuple(parsed)


def _declared_count(supplied: Mapping[str, Any], script: int) -> None:
    if "script_count" not in supplied:
        return
    value = _whole(supplied, "script_count")
    if value != script:
        raise ContractViolation("INVALID_PARAMETER", "script_count does not match the revisions")


def _limit(supplied: Mapping[str, Any], key: str, cap: int, over_message: str) -> int:
    value = _whole(supplied, key)
    if value > cap:
        raise ContractViolation("INVALID_PARAMETER", over_message)
    return value


def _whole(supplied: Mapping[str, Any], key: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a negative value")
    return value


def _outputs(
    expected: int,
    trace: Sequence[RepairAttempt],
    used: int,
    remaining: int,
    goal_verified: bool,
    stop_reason: str,
    accepted: int | None,
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (
            ScalarValue(state="finite", value=step.attempt, unit="count"),
            ScalarValue(state="finite", value=step.proposed_cents, unit="cents"),
            ScalarValue(state="finite", value=step.signed_difference, unit="cents"),
            ScalarValue(state="finite", value=1 if step.verified else 0, unit="count"),
            ScalarValue(state="finite", value=step.consumed, unit="count"),
            ScalarValue(state="finite", value=step.remaining_budget, unit="count"),
        )
        for step in trace
    )
    outputs = [
        _count("expected_final_cents", expected, "cents"),
        _table(rows),
        _count("validation_count", len(trace), "count"),
        _count("revisions_used", used, "count"),
        _count("remaining_budget", remaining, "count"),
        _count("goal_verified", 1 if goal_verified else 0, "count"),
        _count("stop_reason", _STOP_CODES[stop_reason], "count"),
    ]
    if accepted is not None:
        outputs.append(_count("accepted_price", accepted, "cents"))
    return tuple(outputs)


def _count(output_id: str, value: int, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _table(rows: tuple[tuple[ScalarValue, ...], ...]) -> OutputValue:
    column_ids = (
        "attempt",
        "proposed_cents",
        "signed_difference",
        "verified",
        "consumed",
        "remaining_budget",
    )
    return OutputValue(
        output_id="trace",
        table=TablePayload(
            column_ids=column_ids,
            columns=tuple(
                ColumnSpec(column_id=column_id, value_type="int", unit=None)
                for column_id in column_ids
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )
