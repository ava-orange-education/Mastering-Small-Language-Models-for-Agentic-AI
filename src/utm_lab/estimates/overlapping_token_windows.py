"""Overlapping token windows over a caller-supplied token sequence.

C11-A03 and C11-A05, Chapter 11 section 2, pp. 254-258, and Code 11.1.py,
pp. 257-258, are the public references. Fixed token windows and returned
source offsets are a supplementary adaptation of the whitespace-word listing.
"""

from collections.abc import Mapping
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
from utm_lab.contracts.units import WINDOW_EXPERIMENT_ID

_MAX_SOURCE = 8
_MAX_LENGTH = 16
_MAX_TOKEN = 32
_MAX_WIDTH = 8
_MAX_CHUNKS = 6
_MAX_EMITTED = 20
_MAX_WORK = 20
_MAX_SERIAL = 28
_TABLE_ROW_LIMIT = 64
_SUPPLIED_KEYS = ("source_id", "token_ids", "w", "o")


class TokenWindow(BaseModel):
    """One half-open source span and its exact token slice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: StrictStr
    start: StrictInt
    end: StrictInt
    tokens: tuple[int, ...]


class OverlappingWindowResult(BaseModel):
    """Ordered windows and the derived chunk accounting."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: StrictStr
    token_ids: tuple[int, ...]
    w: StrictInt
    o: StrictInt
    stride: StrictInt
    windows: tuple[TokenWindow, ...]
    chunk_count: StrictInt
    input_token_count: StrictInt
    emitted_token_count: StrictInt
    overlap_overhead: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_overlapping_windows(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate identifiers and derived output bounds before slicing."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    source_id = _source_id(supplied)
    token_ids = _token_ids(supplied)
    width = _width(supplied)
    overlap = _overlap(supplied, width)
    _derived_bounds(source_id, len(token_ids), width, overlap)
    return _checked(
        experiment,
        {
            "source_id": source_id,
            "token_ids": token_ids,
            "w": width,
            "o": overlap,
        },
    )


def estimate_overlapping_windows(
    raw: Mapping[str, Any] | None = None,
) -> OverlappingWindowResult:
    """Resolve one request, then materialize its windows."""
    experiment = _descriptor()
    resolved = resolve_overlapping_windows(experiment, {} if raw is None else raw)
    return _assemble(resolved, materialize_windows(resolved["token_ids"], resolved["w"], resolved["o"]))


def materialize_windows(
    token_ids: tuple[int, ...] | list[int],
    width: int,
    overlap: int,
) -> tuple[TokenWindow, ...]:
    """Emit half-open windows, stopping at the first window that reaches L."""
    tokens = tuple(token_ids)
    length = len(tokens)
    if length == 0:
        return ()
    stride = width - overlap
    start = 0
    windows: list[TokenWindow] = []
    while True:
        end = min(start + width, length)
        windows.append(
            TokenWindow(
                source_id="",
                start=start,
                end=end,
                tokens=tokens[start:end],
            )
        )
        if end == length:
            return tuple(windows)
        start += stride


def _assemble(
    resolved: Mapping[str, Any],
    windows: tuple[TokenWindow, ...],
) -> OverlappingWindowResult:
    source_id = resolved["source_id"]
    token_ids = tuple(resolved["token_ids"])
    width = resolved["w"]
    overlap = resolved["o"]
    stride = width - overlap
    length = len(token_ids)
    count, emitted, overhead = _accounting(length, width, overlap)
    bound = tuple(
        TokenWindow(
            source_id=source_id,
            start=window.start,
            end=window.end,
            tokens=window.tokens,
        )
        for window in windows
    )
    if len(bound) != count or sum(len(window.tokens) for window in bound) != emitted:
        raise ContractViolation("OUTPUT_CONTRACT", "window materialization disagreed with the derived count")
    return OverlappingWindowResult(
        source_id=source_id,
        token_ids=token_ids,
        w=width,
        o=overlap,
        stride=stride,
        windows=bound,
        chunk_count=count,
        input_token_count=length,
        emitted_token_count=emitted,
        overlap_overhead=overhead,
        outputs=_outputs(bound, count, length, emitted, overhead, stride),
    )


def _accounting(length: int, width: int, overlap: int) -> tuple[int, int, int]:
    if length == 0:
        return 0, 0, 0
    stride = width - overlap
    count = 1 + (max(0, length - width) + stride - 1) // stride
    emitted = length + (count - 1) * overlap
    return count, emitted, emitted - length


def _derived_bounds(source_id: str, length: int, width: int, overlap: int) -> None:
    count, emitted, _overhead = _accounting(length, width, overlap)
    if count > _MAX_CHUNKS:
        raise ContractViolation("INVALID_PARAMETER", "chunk count exceeds the declared bound")
    if emitted > _MAX_EMITTED:
        raise ContractViolation("INVALID_PARAMETER", "emitted token count exceeds the declared bound")
    if length + len(source_id) > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "aggregate work exceeds the declared bound")
    if emitted + count + len(source_id) > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized window output exceeds the declared bound",
        )


def _source_id(supplied: Mapping[str, Any]) -> str:
    if "source_id" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "source_id is required")
    value = supplied["source_id"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "source_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "source_id requires a string")
    if value == "":
        raise ContractViolation("INVALID_PARAMETER", "source id must be nonempty")
    if len(value) > _MAX_SOURCE:
        raise ContractViolation("INVALID_PARAMETER", "source id exceeds the declared bound")
    return value


def _token_ids(supplied: Mapping[str, Any]) -> tuple[int, ...]:
    if "token_ids" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "token_ids is required")
    value = supplied["token_ids"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "token_ids rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "token_ids requires a list")
    if len(value) > _MAX_LENGTH:
        raise ContractViolation("INVALID_PARAMETER", "input length exceeds the declared bound")
    items: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "token id requires an int")
        if item < 0:
            raise ContractViolation("INVALID_PARAMETER", "token id must be nonnegative")
        if item > _MAX_TOKEN:
            raise ContractViolation("INVALID_PARAMETER", "token id exceeds the declared bound")
        items.append(item)
    return tuple(items)


def _width(supplied: Mapping[str, Any]) -> int:
    if "w" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "w is required")
    value = supplied["w"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "w rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "w requires an int")
    if value < 1:
        raise ContractViolation("INVALID_PARAMETER", "window width must be positive")
    if value > _MAX_WIDTH:
        raise ContractViolation("INVALID_PARAMETER", "window width exceeds the declared bound")
    return value


def _overlap(supplied: Mapping[str, Any], width: int) -> int:
    if "o" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "o is required")
    value = supplied["o"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "o rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "o requires an int")
    if value < 0 or value >= width:
        raise ContractViolation("INVALID_PARAMETER", "overlap must satisfy 0 <= o < w")
    return value


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == WINDOW_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged overlapping window descriptor is missing")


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


def _outputs(
    windows: tuple[TokenWindow, ...],
    count: int,
    length: int,
    emitted: int,
    overhead: int,
    stride: int,
) -> tuple[OutputValue, ...]:
    return (
        _span_table(windows),
        _token_table(windows),
        _count("chunk_count", count),
        _count("input_token_count", length),
        _count("emitted_token_count", emitted),
        _count("overlap_overhead", overhead),
        _count("stride", stride),
    )


def _span_table(windows: tuple[TokenWindow, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="count"),
            ScalarValue(state="finite", value=window.start, unit="count"),
            ScalarValue(state="finite", value=window.end, unit="count"),
        )
        for index, window in enumerate(windows)
    )
    return _table("spans", ("chunk", "start", "end"), ("int", "int", "int"), rows)


def _token_table(windows: tuple[TokenWindow, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="count"),
            ScalarValue(state="finite", value=offset, unit="count"),
            ScalarValue(state="finite", value=token, unit="count"),
        )
        for index, window in enumerate(windows)
        for offset, token in enumerate(window.tokens)
    )
    return _table("tokens", ("chunk", "offset", "token_id"), ("int", "int", "int"), rows)


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    value_types: tuple[str, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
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


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
