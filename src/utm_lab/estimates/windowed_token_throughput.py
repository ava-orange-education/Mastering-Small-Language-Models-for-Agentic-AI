"""Windowed token throughput from supplied synthetic emissions.

C14-M03, p. 337, is the public reference. The half-open observation window,
timestamp fixtures, and per-request counts are supplementary. Each timestamp
denotes one synthetic output token emission.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import THROUGHPUT_EXPERIMENT_ID

_START = "window_start_ms"
_END = "window_end_ms"
_REQUESTS = "requests"
_COUNT = "request_count"
_ROW_KEYS = ("request_id", "emissions")
_TIME_MAX = 1_000_000
_REQUEST_MAX = 8
_EMISSION_MAX = 16
_AGGREGATE_MAX = 32
_ID_MAX = 16
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
)
_TABLE_ROW_LIMIT = 8


class WindowedThroughput(BaseModel):
    """Duration, declaration-order counts, and the aggregate token rate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_start_ms: StrictInt
    window_end_ms: StrictInt
    request_ids: tuple[StrictStr, ...]
    counts: tuple[StrictInt, ...]
    duration_ms: StrictInt
    token_count: StrictInt
    tokens_per_second: StrictFloat
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_windowed_throughput(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the half-open window and every emission list before a lease."""
    unknown = set(supplied) - {_START, _END, _REQUESTS, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    start = _millis(supplied, _START)
    end = _millis(supplied, _END)
    if end <= start:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "window_end_ms must be greater than window_start_ms",
        )
    requests = _requests(supplied.get(_REQUESTS, _MISSING))
    _declared_count(supplied, len(requests))
    return _checked(
        experiment,
        {
            _START: start,
            _END: end,
            _REQUESTS: [[request_id, *(str(timestamp) for timestamp in emissions)] for request_id, emissions in requests],
            _COUNT: len(requests),
        },
    )


def estimate_windowed_throughput(raw: Mapping[str, Any] | None = None) -> WindowedThroughput:
    """Resolve one supplied window, then count its in-window emissions."""
    experiment = _descriptor()
    resolved = resolve_windowed_throughput(experiment, {} if raw is None else raw)
    return evaluate_windowed_throughput(resolved)


def evaluate_windowed_throughput(resolved: Mapping[str, Any]) -> WindowedThroughput:
    """Count a window that has already passed validation."""
    start = resolved[_START]
    end = resolved[_END]
    rows = tuple((row[0], tuple(int(item) for item in row[1:])) for row in resolved[_REQUESTS])
    counts = tuple(
        sum(1 for timestamp in emissions if start <= timestamp < end) for _request_id, emissions in rows
    )
    token_count = sum(counts)
    duration = end - start
    rate = (1000 * token_count) / duration
    ids = tuple(request_id for request_id, _emissions in rows)
    evidence = throughput_evidence(duration, token_count, rate, ids, counts)
    return WindowedThroughput(
        window_start_ms=start,
        window_end_ms=end,
        request_ids=ids,
        counts=counts,
        duration_ms=duration,
        token_count=token_count,
        tokens_per_second=rate,
        evidence=evidence,
        outputs=_outputs(duration, token_count, rate, counts),
    )


def throughput_evidence(
    duration_ms: int,
    token_count: int,
    tokens_per_second: float,
    request_ids: tuple[str, ...],
    counts: tuple[int, ...],
) -> str:
    """Join the duration, aggregate rate, and declaration-order counts."""
    pairs = ",".join(f"{request_id}:{count}" for request_id, count in zip(request_ids, counts, strict=True))
    return f"{duration_ms}|{token_count}|{tokens_per_second}|{pairs}"


class _Missing:
    pass


_MISSING = _Missing()


def _millis(supplied: Mapping[str, Any], key: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    return _integer(supplied[key], key)


def _requests(value: Any) -> tuple[tuple[str, tuple[int, ...]], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "requests is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "requests rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "requests requires a list")
    if len(value) > _REQUEST_MAX:
        raise ContractViolation("INVALID_PARAMETER", "requests exceeds its bound")
    parsed = tuple(_request(item) for item in value)
    ids = [request_id for request_id, _emissions in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate request id")
    if sum(len(emissions) for _request_id, emissions in parsed) > _AGGREGATE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "aggregate exceeds its bound")
    return parsed


def _request(value: Any) -> tuple[str, tuple[int, ...]]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "requests contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"requests.{missing} is required")
        return _identifier(value["request_id"]), _emissions(value["emissions"])
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "requests rows require a request id")
    if (
        len(value) == 2
        and not isinstance(value[1], (str, bytes))
        and isinstance(value[1], Sequence)
    ):
        return _identifier(value[0]), _emissions(value[1])
    return _identifier(value[0]), _emissions(value[1:])


def _emissions(value: Any) -> tuple[int, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "emissions rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "emissions requires a list")
    if len(value) > _EMISSION_MAX:
        raise ContractViolation("INVALID_PARAMETER", "emissions exceeds its bound")
    timestamps = tuple(_integer(item, "timestamp_ms") for item in value)
    decreasing = any(timestamps[index] < timestamps[index - 1] for index in range(1, len(timestamps)))
    if decreasing:
        raise ContractViolation("INVALID_PARAMETER", "timestamps are decreasing")
    return timestamps


def _integer(value: Any, name: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is int:
        number = value
    elif type(value) is str and value.isdigit() and str(int(value)) == value:
        number = int(value)
    else:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if number < 0 or number > _TIME_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return number


def _identifier(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "request_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "request_id requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "request_id must be 1 to 16 characters from A-Za-z0-9._-",
        )
    return value


def _declared_count(supplied: Mapping[str, Any], actual: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "request_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "request_count requires an int")
    if value != actual:
        raise ContractViolation("INVALID_PARAMETER", "request_count does not match the supplied requests")


def _outputs(
    duration_ms: int,
    token_count: int,
    tokens_per_second: float,
    counts: tuple[int, ...],
) -> tuple[OutputValue, ...]:
    rows = tuple((ScalarValue(state="finite", value=count, unit="count"),) for count in counts)
    return (
        _count_output("duration_ms", duration_ms, "ms"),
        _count_output("token_count", token_count, "count"),
        OutputValue(
            output_id="tokens_per_second",
            scalar=ScalarValue(state="finite", value=tokens_per_second, unit="tokens/s"),
        ),
        OutputValue(
            output_id="request_counts",
            table=TablePayload(
                column_ids=("count",),
                columns=(ColumnSpec(column_id="count", value_type="int", unit="count"),),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_TABLE_ROW_LIMIT,
            ),
        ),
    )


def _count_output(output_id: str, value: int, unit: str) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == THROUGHPUT_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged windowed throughput descriptor is missing")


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
