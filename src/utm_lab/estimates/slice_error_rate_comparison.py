"""Compare error rates across synthetic, non-overlapping slices.

C15-A08, C15-A09, and Chapter 15 section 5, pp. 361-362, are the public
references. Count bounds, the pooled rate, and the rate spread are
supplementary. The result describes the supplied fixture only.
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
from utm_lab.contracts.units import SLICE_EXPERIMENT_ID

_SLICES = "slices"
_COUNT = "slice_count"
_ROW_KEYS = ("slice_id", "sample_count", "error_count")
_SLICE_MAX = 8
_ID_MAX = 16
_COUNT_MAX = 10_000
_ZERO_SAMPLE = "zero_sample_count"
_ZERO_TOTAL = "zero_total_sample_count"
_FEW = "insufficient_nonempty_slices"
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
)
_ROW_LIMIT = 8


class SliceErrorRates(BaseModel):
    """Ordered slice rates, the pooled rate, and the rate spread."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slice_ids: tuple[StrictStr, ...]
    sample_counts: tuple[StrictInt, ...]
    error_counts: tuple[StrictInt, ...]
    rates: tuple[StrictFloat | None, ...]
    pooled_errors: StrictInt
    pooled_samples: StrictInt
    pooled_rate: StrictFloat | None
    spread: StrictFloat | None
    minimum_id: StrictStr | None
    maximum_id: StrictStr | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_slice_error_rates(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every slice and the derived count before a lease."""
    unknown = set(supplied) - {_SLICES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    slices = _slices(supplied.get(_SLICES, _MISSING))
    _declared_count(supplied, len(slices))
    return _checked(
        experiment,
        {
            _SLICES: [
                [slice_id, str(sample), str(errors)]
                for slice_id, sample, errors in slices
            ],
            _COUNT: len(slices),
        },
    )


def estimate_slice_error_rates(raw: Mapping[str, Any] | None = None) -> SliceErrorRates:
    """Resolve one fixture, then compare its slice error rates."""
    experiment = _descriptor()
    resolved = resolve_slice_error_rates(experiment, {} if raw is None else raw)
    return evaluate_slice_error_rates(resolved)


def evaluate_slice_error_rates(resolved: Mapping[str, Any]) -> SliceErrorRates:
    """Compare slices that have already passed validation."""
    rows = tuple(
        (row[0], int(row[1]), int(row[2]))
        for row in resolved[_SLICES]
    )
    rates = tuple(None if sample == 0 else errors / sample for _id, sample, errors in rows)
    pooled_errors = sum(errors for _id, _sample, errors in rows)
    pooled_samples = sum(sample for _id, sample, _errors in rows)
    pooled = None if pooled_samples == 0 else pooled_errors / pooled_samples
    nonempty = [
        (index, slice_id, sample, errors)
        for index, (slice_id, sample, errors) in enumerate(rows)
        if sample > 0
    ]
    minimum_id = None
    maximum_id = None
    spread = None
    if len(nonempty) >= 2:
        minimum = nonempty[0]
        maximum = nonempty[0]
        for candidate in nonempty[1:]:
            if _smaller(candidate, minimum):
                minimum = candidate
            elif _larger(candidate, maximum):
                maximum = candidate
        minimum_id = minimum[1]
        maximum_id = maximum[1]
        spread = _spread(minimum, maximum)
    return _result(
        rows,
        rates,
        pooled_errors,
        pooled_samples,
        pooled,
        spread,
        minimum_id,
        maximum_id,
    )


def slice_evidence(
    rows: tuple[tuple[str, int, int], ...],
    rates: tuple[float | None, ...],
    pooled_errors: int,
    pooled_samples: int,
    pooled_rate: float | None,
    spread: float | None,
    minimum_id: str | None,
    maximum_id: str | None,
) -> str:
    """Join exact counts, rates, and the chosen extrema."""
    body = ",".join(
        f"{slice_id}:{errors}/{sample}:{_shown(rate)}"
        for (slice_id, sample, errors), rate in zip(rows, rates, strict=True)
    )
    ends = "" if minimum_id is None or maximum_id is None else f"{minimum_id}>{maximum_id}"
    return (
        f"{pooled_errors}/{pooled_samples}|{_shown_total(pooled_rate)}|"
        f"{_shown_spread(spread)}|{ends}|{body}"
    )


class _Missing:
    pass


_MISSING = _Missing()


def _slices(value: Any) -> tuple[tuple[str, int, int], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "slices is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "slices rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "slices requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "slices requires a row")
    if len(value) > _SLICE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "slices exceeds its bound")
    parsed = tuple(_slice(item) for item in value)
    ids = [slice_id for slice_id, _sample, _errors in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate slice id")
    return parsed


def _slice(value: Any) -> tuple[str, int, int]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "slices contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"slices.{missing} is required")
        slice_id = _identifier(value["slice_id"])
        sample = _integer(value["sample_count"], "sample_count")
        errors = _integer(value["error_count"], "error_count")
    elif isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "slices rows require three fields")
    else:
        slice_id = _identifier(value[0])
        sample = _integer(value[1], "sample_count")
        errors = _integer(value[2], "error_count")
    if errors > sample:
        raise ContractViolation("INVALID_PARAMETER", "error_count exceeds sample_count")
    return slice_id, sample, errors


def _integer(value: Any, name: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is int:
        number = value
    elif type(value) is str and value.isdigit() and str(int(value)) == value:
        number = int(value)
    else:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if number < 0 or number > _COUNT_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return number


def _identifier(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "slice_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "slice_id requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "slice_id must be 1 to 16 characters from A-Za-z0-9._-",
        )
    return value


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "slice_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "slice_count requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", "slice_count does not match the supplied slices")


def _smaller(
    candidate: tuple[int, str, int, int],
    current: tuple[int, str, int, int],
) -> bool:
    _index, _cid, sample, errors = candidate
    _cindex, _sid, current_sample, current_errors = current
    return errors * current_sample < current_errors * sample


def _larger(
    candidate: tuple[int, str, int, int],
    current: tuple[int, str, int, int],
) -> bool:
    _index, _cid, sample, errors = candidate
    _cindex, _sid, current_sample, current_errors = current
    return errors * current_sample > current_errors * sample


def _spread(
    minimum: tuple[int, str, int, int],
    maximum: tuple[int, str, int, int],
) -> float:
    _min_index, _min_id, min_sample, min_errors = minimum
    _max_index, _max_id, max_sample, max_errors = maximum
    numerator = max_errors * min_sample - min_errors * max_sample
    return numerator / (max_sample * min_sample)


def _shown(rate: float | None) -> str:
    if rate is None:
        return _ZERO_SAMPLE
    return str(rate)


def _shown_total(rate: float | None) -> str:
    if rate is None:
        return _ZERO_TOTAL
    return str(rate)


def _shown_spread(spread: float | None) -> str:
    if spread is None:
        return _FEW
    return str(spread)


def _result(
    rows: tuple[tuple[str, int, int], ...],
    rates: tuple[float | None, ...],
    pooled_errors: int,
    pooled_samples: int,
    pooled_rate: float | None,
    spread: float | None,
    minimum_id: str | None,
    maximum_id: str | None,
) -> SliceErrorRates:
    evidence = slice_evidence(
        rows,
        rates,
        pooled_errors,
        pooled_samples,
        pooled_rate,
        spread,
        minimum_id,
        maximum_id,
    )
    return SliceErrorRates(
        slice_ids=tuple(slice_id for slice_id, _sample, _errors in rows),
        sample_counts=tuple(sample for _slice_id, sample, _errors in rows),
        error_counts=tuple(errors for _slice_id, _sample, errors in rows),
        rates=rates,
        pooled_errors=pooled_errors,
        pooled_samples=pooled_samples,
        pooled_rate=pooled_rate,
        spread=spread,
        minimum_id=minimum_id,
        maximum_id=maximum_id,
        evidence=evidence,
        outputs=_outputs(rows, rates, pooled_errors, pooled_samples, pooled_rate, spread),
    )


def _outputs(
    rows: tuple[tuple[str, int, int], ...],
    rates: tuple[float | None, ...],
    pooled_errors: int,
    pooled_samples: int,
    pooled_rate: float | None,
    spread: float | None,
) -> tuple[OutputValue, ...]:
    slice_rows = tuple(
        (
            ScalarValue(state="finite", value=sample, unit="count"),
            ScalarValue(state="finite", value=errors, unit="count"),
            _ratio(rate, _ZERO_SAMPLE),
        )
        for (_slice_id, sample, errors), rate in zip(rows, rates, strict=True)
    )
    return (
        _table(
            "slice_rates",
            ("sample_count", "error_count", "error_rate"),
            ("int", "int", "tagged_scalar"),
            slice_rows,
            _ROW_LIMIT,
        ),
        _count("pooled_error_count", pooled_errors),
        _count("pooled_sample_count", pooled_samples),
        _one("pooled_rate", _ratio(pooled_rate, _ZERO_TOTAL)),
        _one("rate_spread", _ratio(spread, _FEW)),
    )


def _ratio(value: float | None, reason: str) -> ScalarValue:
    if value is None:
        return ScalarValue(state="unavailable", reason_code=reason, unit="ratio")
    return ScalarValue(state="finite", value=value, unit="ratio")


def _one(output_id: str, cell: ScalarValue) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit="ratio"),),
            rows=((cell,),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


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
        if experiment.experiment_id == SLICE_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged slice error descriptor is missing")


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
