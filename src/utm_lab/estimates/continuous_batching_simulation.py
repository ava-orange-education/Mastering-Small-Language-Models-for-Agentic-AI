"""Logical-tick FIFO continuous batching over supplied requests.

C14-A05 and Chapter 14 section 4, pp. 336-338, are the public references.
The FIFO policy, logical ticks, fixed slot cap, and one-token-per-active-request
rule are supplementary. No real scheduler or clock is used.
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
from utm_lab.contracts.units import BATCH_EXPERIMENT_ID

_HORIZON = "horizon_ticks"
_ACTIVE = "max_active"
_REQUESTS = "requests"
_WORK = "work_units"
_ROW_KEYS = ("request_id", "arrival_tick", "output_tokens")
_HORIZON_MAX = 16
_ACTIVE_MAX = 8
_REQUEST_MAX = 8
_OUTPUT_MAX = 16
_WORK_MAX = 32
_AGGREGATE_MAX = 64
_ARRIVAL_MAX = 15
_ID_MAX = 16
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
)
_QUEUED = "queued"
_RUNNING = "active"
_DONE = "completed"
_STATUS_CODE = {_QUEUED: 1, _RUNNING: 2, _DONE: 3}
_NOT_REACHED = "not_reached"
_TICK_ROW_LIMIT = 16
_REQUEST_ROW_LIMIT = 8


class _Request(BaseModel):
    """One supplied request and the stages reached inside the horizon."""

    model_config = ConfigDict(extra="forbid", frozen=False)

    request_id: StrictStr
    arrival_tick: StrictInt
    output_tokens: StrictInt
    generated: StrictInt = 0
    status: StrictStr = _QUEUED
    admission_tick: int | None = None
    first_token_tick: int | None = None
    final_token_tick: int | None = None


class ContinuousBatch(BaseModel):
    """Tick traces, request stages, emitted tokens, and the peak slot count."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    horizon_ticks: StrictInt
    max_active: StrictInt
    total_emitted: StrictInt
    peak_active: StrictInt
    admissions: tuple[tuple[StrictStr, ...], ...]
    emissions: tuple[tuple[StrictStr, ...], ...]
    completions: tuple[tuple[StrictStr, ...], ...]
    request_ids: tuple[StrictStr, ...]
    statuses: tuple[StrictStr, ...]
    admission_ticks: tuple[int | None, ...]
    first_token_ticks: tuple[int | None, ...]
    final_token_ticks: tuple[int | None, ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_continuous_batching(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the horizon, slot cap, and request rows before a lease."""
    unknown = set(supplied) - {_HORIZON, _ACTIVE, _REQUESTS, _WORK}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    horizon = _span(supplied, _HORIZON, _HORIZON_MAX)
    max_active = _span(supplied, _ACTIVE, _ACTIVE_MAX)
    work = horizon * max_active
    if work > _WORK_MAX:
        raise ContractViolation("INVALID_PARAMETER", "work exceeds its bound")
    requests = _requests(supplied.get(_REQUESTS, _MISSING), horizon)
    _declared_work(supplied, work)
    return _checked(
        experiment,
        {
            _HORIZON: horizon,
            _ACTIVE: max_active,
            _REQUESTS: [
                [request_id, str(arrival), str(length)]
                for request_id, arrival, length in requests
            ],
            _WORK: work,
        },
    )


def estimate_continuous_batching(raw: Mapping[str, Any] | None = None) -> ContinuousBatch:
    """Resolve one supplied batch, then run its logical ticks."""
    experiment = _descriptor()
    resolved = resolve_continuous_batching(experiment, {} if raw is None else raw)
    return evaluate_continuous_batching(resolved)


def evaluate_continuous_batching(resolved: Mapping[str, Any]) -> ContinuousBatch:
    """Simulate a batch that has already passed validation."""
    horizon = resolved[_HORIZON]
    max_active = resolved[_ACTIVE]
    jobs = [
        _Request(request_id=row[0], arrival_tick=int(row[1]), output_tokens=int(row[2]))
        for row in resolved[_REQUESTS]
    ]
    queue: list[_Request] = []
    active: list[_Request] = []
    cursor = 0
    admissions: list[tuple[str, ...]] = []
    emissions: list[tuple[str, ...]] = []
    completions: list[tuple[str, ...]] = []
    total = 0
    peak = 0
    for tick in range(horizon):
        while cursor < len(jobs) and jobs[cursor].arrival_tick == tick:
            queue.append(jobs[cursor])
            cursor += 1
        admitted: list[str] = []
        while len(active) < max_active and queue:
            job = queue.pop(0)
            job.admission_tick = tick
            job.status = _RUNNING
            active.append(job)
            admitted.append(job.request_id)
        emitted: list[str] = []
        finished: list[str] = []
        remaining: list[_Request] = []
        for job in active:
            job.generated += 1
            if job.first_token_tick is None:
                job.first_token_tick = tick
            emitted.append(job.request_id)
            if job.generated == job.output_tokens:
                job.final_token_tick = tick
                job.status = _DONE
                finished.append(job.request_id)
            else:
                remaining.append(job)
        active = remaining
        admissions.append(tuple(admitted))
        emissions.append(tuple(emitted))
        completions.append(tuple(finished))
        total += len(emitted)
        peak = max(peak, len(emitted))
    return _result(
        horizon,
        max_active,
        total,
        peak,
        tuple(admissions),
        tuple(emissions),
        tuple(completions),
        tuple(jobs),
    )


def batch_evidence(
    total_emitted: int,
    peak_active: int,
    admissions: tuple[tuple[str, ...], ...],
    emissions: tuple[tuple[str, ...], ...],
    completions: tuple[tuple[str, ...], ...],
    jobs: tuple[_Request, ...],
) -> str:
    """Join the tick traces and the per-request stages."""
    ticks = ";".join(
        f"{tick}:{','.join(admitted)}/{','.join(emitted)}/{','.join(finished)}"
        for tick, (admitted, emitted, finished) in enumerate(
            zip(admissions, emissions, completions, strict=True)
        )
    )
    requests = ";".join(
        ":".join(
            (
                job.request_id,
                job.status,
                _shown(job.admission_tick),
                _shown(job.first_token_tick),
                _shown(job.final_token_tick),
            )
        )
        for job in jobs
    )
    return f"{total_emitted}|{peak_active}|{ticks}|{requests}"


class _Missing:
    pass


_MISSING = _Missing()


def _span(supplied: Mapping[str, Any], key: str, high: int) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    return _integer(supplied[key], key, 1, high)


def _requests(value: Any, horizon: int) -> tuple[tuple[str, int, int], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "requests is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "requests rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "requests requires a list")
    if len(value) > _REQUEST_MAX:
        raise ContractViolation("INVALID_PARAMETER", "requests exceeds its bound")
    parsed = tuple(_request(item, horizon) for item in value)
    ids = [request_id for request_id, _arrival, _length in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate request id")
    if any(parsed[index][1] < parsed[index - 1][1] for index in range(1, len(parsed))):
        raise ContractViolation("INVALID_PARAMETER", "arrival ticks are decreasing")
    if sum(length for _request_id, _arrival, length in parsed) > _AGGREGATE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "aggregate exceeds its bound")
    return parsed


def _request(value: Any, horizon: int) -> tuple[str, int, int]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "requests contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"requests.{missing} is required")
        request_id = _identifier(value["request_id"])
        arrival = _integer(value["arrival_tick"], "arrival_tick", 0, _ARRIVAL_MAX)
        length = _integer(value["output_tokens"], "output_tokens", 1, _OUTPUT_MAX)
    elif isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "requests rows require three fields")
    else:
        request_id = _identifier(value[0])
        arrival = _integer(value[1], "arrival_tick", 0, _ARRIVAL_MAX)
        length = _integer(value[2], "output_tokens", 1, _OUTPUT_MAX)
    if arrival >= horizon:
        raise ContractViolation("INVALID_PARAMETER", "arrival_tick is outside the horizon")
    return request_id, arrival, length


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is int:
        number = value
    elif type(value) is str and value.isdigit() and str(int(value)) == value:
        number = int(value)
    else:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if number < low or number > high:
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


def _declared_work(supplied: Mapping[str, Any], work: int) -> None:
    if _WORK not in supplied:
        return
    value = supplied[_WORK]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "work_units rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "work_units requires an int")
    if value != work:
        raise ContractViolation("INVALID_PARAMETER", "work_units does not match the supplied horizon")


def _shown(value: int | None) -> str:
    if value is None:
        return _NOT_REACHED
    return str(value)


def _result(
    horizon: int,
    max_active: int,
    total: int,
    peak: int,
    admissions: tuple[tuple[str, ...], ...],
    emissions: tuple[tuple[str, ...], ...],
    completions: tuple[tuple[str, ...], ...],
    jobs: tuple[_Request, ...],
) -> ContinuousBatch:
    evidence = batch_evidence(total, peak, admissions, emissions, completions, jobs)
    return ContinuousBatch(
        horizon_ticks=horizon,
        max_active=max_active,
        total_emitted=total,
        peak_active=peak,
        admissions=admissions,
        emissions=emissions,
        completions=completions,
        request_ids=tuple(job.request_id for job in jobs),
        statuses=tuple(job.status for job in jobs),
        admission_ticks=tuple(job.admission_tick for job in jobs),
        first_token_ticks=tuple(job.first_token_tick for job in jobs),
        final_token_ticks=tuple(job.final_token_tick for job in jobs),
        evidence=evidence,
        outputs=_outputs(total, peak, admissions, emissions, completions, jobs),
    )


def _outputs(
    total: int,
    peak: int,
    admissions: tuple[tuple[str, ...], ...],
    emissions: tuple[tuple[str, ...], ...],
    completions: tuple[tuple[str, ...], ...],
    jobs: tuple[_Request, ...],
) -> tuple[OutputValue, ...]:
    tick_rows = tuple(
        (
            ScalarValue(state="finite", value=len(admitted), unit="count"),
            ScalarValue(state="finite", value=len(emitted), unit="count"),
            ScalarValue(state="finite", value=len(finished), unit="count"),
        )
        for admitted, emitted, finished in zip(admissions, emissions, completions, strict=True)
    )
    request_rows = tuple(_request_row(job) for job in jobs)
    return (
        _count("total_emitted", total),
        _count("peak_active", peak),
        _table(
            "tick_trace",
            ("admission_count", "emission_count", "completion_count"),
            ("int", "int", "int"),
            tick_rows,
            _TICK_ROW_LIMIT,
        ),
        _table(
            "request_trace",
            ("status", "admission_tick", "first_token_tick", "final_token_tick"),
            ("int", "tagged_scalar", "tagged_scalar", "tagged_scalar"),
            request_rows,
            _REQUEST_ROW_LIMIT,
        ),
    )


def _request_row(job: _Request) -> tuple[ScalarValue, ScalarValue, ScalarValue, ScalarValue]:
    return (
        ScalarValue(state="finite", value=_STATUS_CODE[job.status], unit="count"),
        _tick(job.admission_tick),
        _tick(job.first_token_tick),
        _tick(job.final_token_tick),
    )


def _tick(value: int | None) -> ScalarValue:
    if value is None:
        return ScalarValue(state="unavailable", reason_code=_NOT_REACHED, unit="tick")
    return ScalarValue(state="finite", value=value, unit="tick")


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    value_types: tuple[str, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
    row_limit: int,
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=column_ids,
            columns=tuple(
                ColumnSpec(column_id=column_id, value_type=value_type, unit="count")  # type: ignore[arg-type]
                for column_id, value_type in zip(column_ids, value_types, strict=True)
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=row_limit,
        ),
    )


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == BATCH_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged continuous batching descriptor is missing")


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
