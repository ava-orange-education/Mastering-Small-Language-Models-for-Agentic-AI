"""Synthetic stream counts and token timings from supplied events.

C14-M01, pp. 331-332, Figure 14.4, p. 336, and C14-A08 with Code 14.1.py,
pp. 341-342, are the public references. The typed event fixture and
token-specific metrics are supplementary. Each event denotes one nonempty
transport line, and each token event denotes one generated token.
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
from utm_lab.contracts.units import STREAM_EXPERIMENT_ID

_SUBMISSION = "submission_ms"
_CLOSE = "close_ms"
_EVENTS = "events"
_COUNT = "event_count"
_KINDS = ("metadata", "heartbeat", "token")
_ROW_KEYS = ("timestamp_ms", "kind")
_TIME_MAX = 1_000_000
_EVENT_MAX = 8
_NO_EVENTS = "no_events"
_NO_TOKENS = "no_tokens"
_TABLE_ROW_LIMIT = 8


class SyntheticStream(BaseModel):
    """Line and token counts, timings, and inter-token intervals."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    line_count: StrictInt
    token_count: StrictInt
    time_to_first_line: int | None
    time_to_first_token: int | None
    time_to_final_token: int | None
    close_duration: StrictInt
    intervals: tuple[StrictInt, ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_synthetic_stream(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the closed interval and ordered events before a lease."""
    unknown = set(supplied) - {_SUBMISSION, _CLOSE, _EVENTS, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    submission = _millis(supplied, _SUBMISSION)
    close = _millis(supplied, _CLOSE)
    if close < submission:
        raise ContractViolation("INVALID_PARAMETER", "close_ms is before submission_ms")
    events = _events(supplied.get(_EVENTS, _MISSING))
    for timestamp, _kind in events:
        if timestamp < submission or timestamp > close:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "event timestamp is outside the closed interval",
            )
    if any(events[index][0] < events[index - 1][0] for index in range(1, len(events))):
        raise ContractViolation("INVALID_PARAMETER", "event timestamps are decreasing")
    _declared_count(supplied, len(events))
    return _checked(
        experiment,
        {
            _SUBMISSION: submission,
            _CLOSE: close,
            _EVENTS: [[str(timestamp), kind] for timestamp, kind in events],
            _COUNT: len(events),
        },
    )


def estimate_synthetic_stream(raw: Mapping[str, Any] | None = None) -> SyntheticStream:
    """Resolve one supplied stream, then measure its synthetic timings."""
    experiment = _descriptor()
    resolved = resolve_synthetic_stream(experiment, {} if raw is None else raw)
    return evaluate_synthetic_stream(resolved)


def evaluate_synthetic_stream(resolved: Mapping[str, Any]) -> SyntheticStream:
    """Measure a stream that has already passed validation."""
    submission = resolved[_SUBMISSION]
    events = tuple((int(row[0]), row[1]) for row in resolved[_EVENTS])
    tokens = tuple(timestamp for timestamp, kind in events if kind == "token")
    first_line = None if not events else events[0][0] - submission
    first_token = None if not tokens else tokens[0] - submission
    final_token = None if not tokens else tokens[-1] - submission
    intervals = tuple(tokens[index] - tokens[index - 1] for index in range(1, len(tokens)))
    close_duration = resolved[_CLOSE] - submission
    evidence = stream_evidence(
        len(events),
        len(tokens),
        first_line,
        first_token,
        final_token,
        close_duration,
        intervals,
    )
    return SyntheticStream(
        line_count=len(events),
        token_count=len(tokens),
        time_to_first_line=first_line,
        time_to_first_token=first_token,
        time_to_final_token=final_token,
        close_duration=close_duration,
        intervals=intervals,
        evidence=evidence,
        outputs=_outputs(
            len(events),
            len(tokens),
            first_line,
            first_token,
            final_token,
            close_duration,
            intervals,
        ),
    )


def stream_evidence(
    line_count: int,
    token_count: int,
    first_line: int | None,
    first_token: int | None,
    final_token: int | None,
    close_duration: int,
    intervals: tuple[int, ...],
) -> str:
    """Join the counts, timings, and chronological token gaps."""
    return "|".join(
        (
            str(line_count),
            str(token_count),
            _shown(first_line, _NO_EVENTS),
            _shown(first_token, _NO_TOKENS),
            _shown(final_token, _NO_TOKENS),
            str(close_duration),
            ",".join(str(item) for item in intervals),
        )
    )


class _Missing:
    pass


_MISSING = _Missing()


def _millis(supplied: Mapping[str, Any], key: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    return _integer(supplied[key], key)


def _events(value: Any) -> tuple[tuple[int, str], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "events is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "events rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "events requires a list")
    if len(value) > _EVENT_MAX:
        raise ContractViolation("INVALID_PARAMETER", "events exceeds its bound")
    return tuple(_event(item) for item in value)


def _event(value: Any) -> tuple[int, str]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "events contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"events.{missing} is required")
        timestamp, kind = value["timestamp_ms"], value["kind"]
    elif isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise ContractViolation("INVALID_PARAMETER", "events rows require two fields")
    else:
        timestamp, kind = value
    return _integer(timestamp, "timestamp_ms"), _kind(kind)


def _integer(value: Any, name: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is int:
        number = value
    elif type(value) is str and _canonical_digits(value):
        number = int(value)
    else:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if number < 0 or number > _TIME_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return number


def _canonical_digits(value: str) -> bool:
    return value.isdigit() and str(int(value)) == value


def _kind(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "kind rejects explicit null")
    if type(value) is not str or value not in _KINDS:
        raise ContractViolation("INVALID_PARAMETER", "unknown kind")
    return value


def _declared_count(supplied: Mapping[str, Any], actual: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "event_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "event_count requires an int")
    if value != actual:
        raise ContractViolation("INVALID_PARAMETER", "event_count does not match the supplied events")


def _shown(value: int | None, reason: str) -> str:
    if value is None:
        return reason
    return str(value)


def _outputs(
    line_count: int,
    token_count: int,
    first_line: int | None,
    first_token: int | None,
    final_token: int | None,
    close_duration: int,
    intervals: tuple[int, ...],
) -> tuple[OutputValue, ...]:
    return (
        _count_output("line_count", line_count),
        _count_output("token_count", token_count),
        _timing_output("time_to_first_line", first_line, _NO_EVENTS),
        _timing_output("time_to_first_token", first_token, _NO_TOKENS),
        _timing_output("time_to_final_token", final_token, _NO_TOKENS),
        _count_output("close_duration", close_duration, "ms"),
        _intervals(intervals),
    )


def _timing_output(output_id: str, value: int | None, reason: str) -> OutputValue:
    if value is None:
        cell = ScalarValue(state="unavailable", reason_code=reason, unit="ms")
    else:
        cell = ScalarValue(state="finite", value=value, unit="ms")
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit="ms"),),
            rows=((cell,),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _intervals(intervals: tuple[int, ...]) -> OutputValue:
    rows = tuple((ScalarValue(state="finite", value=item, unit="ms"),) for item in intervals)
    return OutputValue(
        output_id="inter_token_intervals",
        table=TablePayload(
            column_ids=("interval_ms",),
            columns=(ColumnSpec(column_id="interval_ms", value_type="int", unit="ms"),),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_TABLE_ROW_LIMIT,
        ),
    )


def _count_output(output_id: str, value: int, unit: str = "count") -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == STREAM_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged synthetic stream descriptor is missing")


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
