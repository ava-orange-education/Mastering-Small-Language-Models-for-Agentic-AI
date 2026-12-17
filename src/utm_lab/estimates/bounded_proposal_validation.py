"""Accept the first symbolic proposal that satisfies fixed constraints.

C18-M05 and Figure 18.3, Chapter 18 section 3, pp. 425-427, and C18-A03
with Code 18.2.py, p. 427, are the public references. The domains, feedback
codes, trace, and exhaustion representation are supplementary.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import VALIDATION_EXPERIMENT_ID

_PROPOSALS = "proposals"
_MIN = "min_value"
_MAX = "max_value"
_DIVISOR = "divisor"
_ATTEMPTS = "max_attempts"
_COUNT = "proposal_count"
_VALUE_MAX = 10_000
_DIVISOR_MAX = 10_000
_ATTEMPT_MAX = 8
_ACCEPTED = "accepted"
_EXHAUSTED = "exhausted"
_LIMIT = "attempt_limit_reached"
_STREAM = "proposal_stream_exhausted"
_STATUS_CODE = {_ACCEPTED: 1, _EXHAUSTED: 2}
_STOP_CODE = {_ACCEPTED: 0, _LIMIT: 1, _STREAM: 2}
_REASONS = ("out_of_range", "not_divisible")
_Attempt = tuple[int, int, int, tuple[str, ...]]


class ProposalValidation(BaseModel):
    """One fresh attempt trace and its acceptance or exhaustion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: StrictStr
    status_code: StrictInt
    stop_reason: StrictStr
    stop_code: StrictInt
    selected_value: StrictInt | None
    attempt_index: StrictInt | None
    attempt_count: StrictInt
    rejection_count: StrictInt
    attempts: tuple[_Attempt, ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_proposal_validation(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every proposal, including those beyond the attempt limit."""
    unknown = set(supplied) - {_PROPOSALS, _MIN, _MAX, _DIVISOR, _ATTEMPTS, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    proposals = _proposals(supplied.get(_PROPOSALS, _MISSING))
    minimum = _bounded(supplied.get(_MIN, _MISSING), _MIN, -_VALUE_MAX, _VALUE_MAX)
    maximum = _bounded(supplied.get(_MAX, _MISSING), _MAX, -_VALUE_MAX, _VALUE_MAX)
    if minimum > maximum:
        raise ContractViolation("INVALID_PARAMETER", "min_value exceeds max_value")
    divisor = _bounded(supplied.get(_DIVISOR, _MISSING), _DIVISOR, 1, _DIVISOR_MAX)
    max_attempts = _bounded(supplied.get(_ATTEMPTS, _MISSING), _ATTEMPTS, 1, _ATTEMPT_MAX)
    _declared_count(supplied, len(proposals))
    return _checked(
        experiment,
        {
            _PROPOSALS: list(proposals),
            _MIN: minimum,
            _MAX: maximum,
            _DIVISOR: divisor,
            _ATTEMPTS: max_attempts,
            _COUNT: len(proposals),
        },
    )


def estimate_proposal_validation(raw: Mapping[str, Any] | None = None) -> ProposalValidation:
    """Resolve one stream, then apply the fixed symbolic validator."""
    experiment = _descriptor()
    resolved = resolve_proposal_validation(experiment, {} if raw is None else raw)
    return evaluate_proposal_validation(resolved)


def evaluate_proposal_validation(resolved: Mapping[str, Any]) -> ProposalValidation:
    """Validate a stream that has already passed preflight."""
    proposals = tuple(int(value) for value in resolved[_PROPOSALS])
    minimum = int(resolved[_MIN])
    maximum = int(resolved[_MAX])
    divisor = int(resolved[_DIVISOR])
    limit = int(resolved[_ATTEMPTS])
    attempts: list[_Attempt] = []
    selected: int | None = None
    index: int | None = None
    for value in proposals:
        if len(attempts) >= limit:
            break
        reasons: list[str] = []
        if value < minimum or value > maximum:
            reasons.append("out_of_range")
        if value % divisor != 0:
            reasons.append("not_divisible")
        attempt_index = len(attempts) + 1
        passed = 0 if reasons else 1
        attempts.append((value, attempt_index, passed, tuple(reasons)))
        if passed:
            selected = value
            index = attempt_index
            break
    if selected is not None:
        status = _ACCEPTED
        stop_reason = _ACCEPTED
    elif len(attempts) >= limit:
        status = _EXHAUSTED
        stop_reason = _LIMIT
    else:
        status = _EXHAUSTED
        stop_reason = _STREAM
    recorded = tuple(attempts)
    rejections = sum(1 for _value, _index, passed, _reasons in recorded if not passed)
    evidence = proposal_evidence(
        status,
        stop_reason,
        selected,
        index,
        rejections,
        minimum,
        maximum,
        divisor,
        limit,
        recorded,
    )
    return ProposalValidation(
        status=status,
        status_code=_STATUS_CODE[status],
        stop_reason=stop_reason,
        stop_code=_STOP_CODE[stop_reason],
        selected_value=selected,
        attempt_index=index,
        attempt_count=len(recorded),
        rejection_count=rejections,
        attempts=recorded,
        evidence=evidence,
        outputs=_outputs(status, stop_reason, selected, index, rejections, recorded),
    )


def proposal_evidence(
    status: str,
    stop_reason: str,
    selected: int | None,
    index: int | None,
    rejections: int,
    minimum: int,
    maximum: int,
    divisor: int,
    limit: int,
    attempts: tuple[_Attempt, ...],
) -> str:
    """Join the fixed constraints with the ordered attempt trace."""
    shown_value = _EXHAUSTED if selected is None else str(selected)
    shown_index = _EXHAUSTED if index is None else str(index)
    shown_stop = "" if stop_reason == _ACCEPTED else stop_reason
    trace = ";".join(
        f"{value}:{attempt}:{('pass' if passed else 'fail')}:{','.join(reasons)}"
        for value, attempt, passed, reasons in attempts
    )
    return (
        f"{status}|{shown_value}|{shown_index}|{len(attempts)}|{rejections}|{shown_stop}|"
        f"{minimum},{maximum},{divisor},{limit}|{trace}"
    )


class _Missing:
    pass


_MISSING = _Missing()


def _proposals(value: Any) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "proposals is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "proposals rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "proposals requires a list")
    if not 1 <= len(value) <= _ATTEMPT_MAX:
        raise ContractViolation("INVALID_PARAMETER", "proposals requires one to eight values")
    return tuple(_bounded(item, "proposals", -_VALUE_MAX, _VALUE_MAX) for item in value)


def _bounded(value: Any, name: str, low: int, high: int) -> int:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if value < low or value > high:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return value


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "proposal_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "proposal_count requires an int")
    if value != count:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "proposal_count does not match the supplied proposals",
        )


def _absent(reason: str, unit: str) -> ScalarValue:
    return ScalarValue(state="unavailable", reason_code=reason, unit=unit)


def _present(value: int, unit: str) -> ScalarValue:
    return ScalarValue(state="finite", value=value, unit=unit)


def _tagged(output_id: str, cell: ScalarValue, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit=unit),),
            rows=((cell,),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _outputs(
    status: str,
    stop_reason: str,
    selected: int | None,
    index: int | None,
    rejections: int,
    attempts: tuple[_Attempt, ...],
) -> tuple[OutputValue, ...]:
    value_cell = _absent(_EXHAUSTED, "count") if selected is None else _present(selected, "count")
    index_cell = _absent(_EXHAUSTED, "count") if index is None else _present(index, "count")
    rows = tuple(
        (
            _present(value, "count"),
            _present(attempt, "count"),
            _present(passed, "count"),
            _present(1 if "out_of_range" in reasons else 0, "count"),
            _present(1 if "not_divisible" in reasons else 0, "count"),
        )
        for value, attempt, passed, reasons in attempts
    )
    columns = ("value", "attempt", "passed", "out_of_range", "not_divisible")
    return (
        OutputValue(
            output_id="status",
            scalar=_present(_STATUS_CODE[status], "count"),
        ),
        OutputValue(
            output_id="stop_code",
            scalar=_present(_STOP_CODE[stop_reason], "count"),
        ),
        OutputValue(
            output_id="attempt_count",
            scalar=_present(len(attempts), "count"),
        ),
        OutputValue(
            output_id="rejection_count",
            scalar=_present(rejections, "count"),
        ),
        _tagged("selected_value", value_cell, "count"),
        _tagged("attempt_index", index_cell, "count"),
        OutputValue(
            output_id="trace",
            table=TablePayload(
                column_ids=columns,
                columns=tuple(
                    ColumnSpec(column_id=column_id, value_type="int", unit="count")
                    for column_id in columns
                ),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_ATTEMPT_MAX,
            ),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == VALIDATION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged proposal validation descriptor is missing")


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
