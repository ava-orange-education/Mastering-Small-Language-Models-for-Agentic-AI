"""Factor one observed sequence from supplied conditional rows.

AC-M15 and AC-M16, Appendix C section 8, pp. 512-514, are the public
references. Input caps, basis-point encoding, an empty initial prefix,
exact fraction reporting, and explicit score masking are supplementary.
The caller supplies every conditional row. This diagnostic does not
generate rows or sample.
"""

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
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
from utm_lab.contracts.units import FACTORIZATION_EXPERIMENT_ID

_VOCAB = "vocabulary_ids"
_OBSERVED = "observed_ids"
_MASSES = "conditional_masses_bps"
_MASK = "score_mask"
_VOCAB_COUNT = "vocabulary_count"
_POSITION_COUNT = "position_count"
_UNIT = 10_000
_ID_MAX = 65_535
_LENGTH_MAX = 8
_PREFIX_LIMIT = 28
_ZERO = "zero_factor"
_SCORED_ZERO = "zero_scored_factor"
_EMPTY = "empty_score"
_KNOWN = {_VOCAB, _OBSERVED, _MASSES, _MASK, _VOCAB_COUNT, _POSITION_COUNT}
_Ratio = tuple[int, int]


class SequenceFactorization(BaseModel):
    """Exact sequence product and the separately scored factors."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vocabulary_ids: tuple[StrictInt, ...]
    observed_ids: tuple[StrictInt, ...]
    conditional_masses_bps: tuple[tuple[StrictInt, ...], ...]
    score_mask: tuple[StrictBool, ...]
    selected_masses_bps: tuple[StrictInt, ...]
    full_probability: _Ratio
    full_log_probability: float | None
    full_log_reason: str | None
    scored_probability: _Ratio
    scored_count: StrictInt
    total_nll: float | None
    total_nll_reason: str | None
    mean_nll: float | None
    mean_nll_reason: str | None
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_sequence_factorization(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the supplied conditionals before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    identifiers = _identifiers(supplied.get(_VOCAB, _MISSING))
    observed = _observed(supplied.get(_OBSERVED, _MISSING), identifiers)
    matrix = _matrix(supplied.get(_MASSES, _MISSING))
    mask = _mask(supplied.get(_MASK, _MISSING))
    if len(matrix) != len(observed) or len(mask) != len(observed):
        raise ContractViolation("INVALID_PARAMETER", "conditional rows do not match observed_ids")
    if any(len(row) != len(identifiers) for row in matrix):
        raise ContractViolation("INVALID_PARAMETER", "conditional rows do not match vocabulary_ids")
    if any(sum(row) != _UNIT for row in matrix):
        raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps does not total 10000")
    _declared(supplied, _VOCAB_COUNT, len(identifiers))
    _declared(supplied, _POSITION_COUNT, len(observed))
    return _checked(
        experiment,
        {
            _VOCAB: list(identifiers),
            _OBSERVED: list(observed),
            _MASSES: [list(row) for row in matrix],
            _MASK: list(mask),
            _VOCAB_COUNT: len(identifiers),
            _POSITION_COUNT: len(observed),
        },
    )


def estimate_sequence_factorization(
    raw: Mapping[str, Any] | None = None,
) -> SequenceFactorization:
    """Resolve one fixed sequence, then factor it."""
    experiment = _descriptor()
    resolved = resolve_sequence_factorization(experiment, {} if raw is None else raw)
    return evaluate_sequence_factorization(resolved)


def evaluate_sequence_factorization(resolved: Mapping[str, Any]) -> SequenceFactorization:
    """Read conditionals that have already passed validation."""
    identifiers = tuple(int(item) for item in resolved[_VOCAB])
    observed = tuple(int(item) for item in resolved[_OBSERVED])
    matrix = tuple(tuple(int(cell) for cell in row) for row in resolved[_MASSES])
    mask = tuple(bool(item) for item in resolved[_MASK])
    columns = {identifier: index for index, identifier in enumerate(identifiers)}
    selected = tuple(matrix[index][columns[target]] for index, target in enumerate(observed))
    scored_masses = tuple(mass for mass, flag in zip(selected, mask, strict=True) if flag)
    full = _product(selected)
    scored = _product(scored_masses)
    zero_positions = tuple(index for index, mass in enumerate(selected) if mass == 0)
    scored_zeros = tuple(
        index
        for index, (mass, flag) in enumerate(zip(selected, mask, strict=True))
        if flag and mass == 0
    )
    full_log, full_reason = _full_log(full, zero_positions)
    total, total_reason, mean, mean_reason = _scored_logs(scored, len(scored_masses), scored_zeros)
    evidence = factorization_evidence(
        observed,
        selected,
        mask,
        full,
        full_log,
        full_reason,
        scored,
        total,
        total_reason,
        mean,
        mean_reason,
    )
    return SequenceFactorization(
        vocabulary_ids=identifiers,
        observed_ids=observed,
        conditional_masses_bps=matrix,
        score_mask=mask,
        selected_masses_bps=selected,
        full_probability=full,
        full_log_probability=full_log,
        full_log_reason=full_reason,
        scored_probability=scored,
        scored_count=len(scored_masses),
        total_nll=total,
        total_nll_reason=total_reason,
        mean_nll=mean,
        mean_nll_reason=mean_reason,
        evidence=evidence,
        outputs=_outputs(
            observed,
            selected,
            mask,
            full,
            full_log,
            full_reason,
            scored,
            len(scored_masses),
            total,
            total_reason,
            mean,
            mean_reason,
        ),
    )


def factorization_evidence(
    observed: tuple[int, ...],
    selected: tuple[int, ...],
    mask: tuple[bool, ...],
    full: _Ratio,
    full_log: float | None,
    full_reason: str | None,
    scored: _Ratio,
    total: float | None,
    total_reason: str | None,
    mean: float | None,
    mean_reason: str | None,
) -> str:
    """Join each prefix, target, selected mass, score flag, and aggregate."""
    steps = "|".join(
        f"{_prefix(observed[:index])}:{target}:{mass}:{int(flag)}"
        for index, (target, mass, flag) in enumerate(zip(observed, selected, mask, strict=True))
    )
    scored_count = len([flag for flag in mask if flag])
    return (
        f"{steps}|{_ratio(full)}|{_shown(full_log, full_reason)}|{_ratio(scored)}|"
        f"{scored_count}|{_shown(total, total_reason)}|{_shown(mean, mean_reason)}"
    )


def _prefix(values: tuple[int, ...]) -> str:
    if not values:
        return "empty"
    return ",".join(str(item) for item in values)


def _ratio(value: _Ratio) -> str:
    return f"{value[0]}/{value[1]}"


def _shown(value: float | None, reason: str | None) -> str:
    if reason is None:
        return str(value)
    if reason == _EMPTY:
        return f"unavailable:{reason}"
    mark = "-inf" if reason.startswith(f"{_ZERO}:") else "+inf"
    return f"{mark}:{reason}"


def _product(masses: tuple[int, ...]) -> _Ratio:
    value = Fraction(1)
    for mass in masses:
        value *= Fraction(mass, _UNIT)
    return (value.numerator, value.denominator)


def _full_log(full: _Ratio, zero_positions: tuple[int, ...]) -> tuple[float | None, str | None]:
    if zero_positions:
        return None, _reason(_ZERO, zero_positions)
    return math.log(full[0]) - math.log(full[1]), None


def _scored_logs(
    scored: _Ratio,
    count: int,
    zero_positions: tuple[int, ...],
) -> tuple[float | None, str | None, float | None, str | None]:
    if count == 0:
        return 0.0, None, None, _EMPTY
    if zero_positions:
        reason = _reason(_SCORED_ZERO, zero_positions)
        return None, reason, None, reason
    total = -(math.log(scored[0]) - math.log(scored[1]))
    return total, None, total / count, None


def _reason(kind: str, positions: tuple[int, ...]) -> str:
    joined = ",".join(str(item) for item in positions)
    return f"{kind}:{joined}"


class _Missing:
    pass


_MISSING = _Missing()


def _identifiers(value: Any) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids rejects an empty list")
    if len(value) > _LENGTH_MAX:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids exceeds its bound")
    rows = tuple(_identifier(item, "vocabulary_ids") for item in value)
    if len(rows) != len(set(rows)):
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids contains a duplicate")
    return rows


def _observed(value: Any, identifiers: tuple[int, ...]) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "observed_ids is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "observed_ids rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "observed_ids requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "observed_ids rejects an empty list")
    if len(value) > _LENGTH_MAX:
        raise ContractViolation("INVALID_PARAMETER", "observed_ids exceeds its bound")
    rows = tuple(_identifier(item, "observed_ids") for item in value)
    if any(item not in identifiers for item in rows):
        raise ContractViolation("INVALID_PARAMETER", "observed_ids contains an unknown identifier")
    return rows


def _identifier(value: Any, key: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0 or value > _ID_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the identifier domain")
    return value


def _matrix(value: Any) -> tuple[tuple[int, ...], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps requires a matrix")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps rejects an empty matrix")
    if len(value) > _LENGTH_MAX:
        raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps exceeds its bound")
    width: int | None = None
    rows: list[tuple[int, ...]] = []
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps must contain lists")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps rejects a ragged matrix")
        if len(row) == 0 or len(row) > _LENGTH_MAX:
            raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps exceeds its bound")
        rows.append(tuple(_cell(item) for item in row))
    return tuple(rows)


def _cell(value: Any) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps requires an int")
    if value < 0 or value > _UNIT:
        raise ContractViolation("INVALID_PARAMETER", "conditional_masses_bps is outside the mass domain")
    return value


def _mask(value: Any) -> tuple[bool, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "score_mask is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "score_mask rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "score_mask requires a list")
    if len(value) > _LENGTH_MAX:
        raise ContractViolation("INVALID_PARAMETER", "score_mask exceeds its bound")
    return tuple(_flag(item) for item in value)


def _flag(value: Any) -> bool:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "score_mask rejects explicit null")
    if type(value) is not bool:
        raise ContractViolation("INVALID_PARAMETER", "score_mask requires a bool")
    return value


def _declared(supplied: Mapping[str, Any], key: str, count: int) -> None:
    if key not in supplied:
        return
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", f"{key} does not match the sequence")


def _number(value: int, unit: str = "1") -> ScalarValue:
    return ScalarValue(state="finite", value=value, unit=unit)


def _real(value: float, unit: str) -> ScalarValue:
    return ScalarValue(state="finite", value=value, unit=unit)


def _tagged(value: float | None, reason: str | None, unit: str) -> ScalarValue:
    if reason is None:
        return _real(value if value is not None else 0.0, unit)
    if reason == _EMPTY:
        return ScalarValue(state="unavailable", reason_code=reason, unit=unit)
    state = "negative_infinity" if reason.startswith(f"{_ZERO}:") else "positive_infinity"
    return ScalarValue(state=state, reason_code=reason, unit=unit)


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    columns: tuple[ColumnSpec, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
    row_limit: int,
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=column_ids,
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=row_limit,
        ),
    )


def _factors(
    observed: tuple[int, ...],
    selected: tuple[int, ...],
    mask: tuple[bool, ...],
) -> OutputValue:
    columns = (
        ColumnSpec(column_id="position", value_type="int", unit="1"),
        ColumnSpec(column_id="target_id", value_type="int", unit="1"),
        ColumnSpec(column_id="mass_bps", value_type="int", unit="bps"),
        ColumnSpec(column_id="scored", value_type="int", unit="1"),
        ColumnSpec(column_id="log_probability", value_type="tagged_scalar", unit="nats"),
    )
    rows = tuple(
        (
            _number(index),
            _number(target),
            _number(mass, "bps"),
            _number(int(flag)),
            _tagged(None if mass == 0 else math.log(mass) - math.log(_UNIT), _factor_reason(index, mass), "nats"),
        )
        for index, (target, mass, flag) in enumerate(zip(observed, selected, mask, strict=True))
    )
    return _table(
        "factors",
        ("position", "target_id", "mass_bps", "scored", "log_probability"),
        columns,
        rows,
        _LENGTH_MAX,
    )


def _factor_reason(index: int, mass: int) -> str | None:
    if mass > 0:
        return None
    return _reason(_ZERO, (index,))


def _prefixes(observed: tuple[int, ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="position", value_type="int", unit="1"),
        ColumnSpec(column_id="offset", value_type="int", unit="1"),
        ColumnSpec(column_id="vocabulary_id", value_type="int", unit="1"),
    )
    rows = tuple(
        (_number(position), _number(offset), _number(token))
        for position in range(len(observed))
        for offset, token in enumerate(observed[:position])
    )
    return _table(
        "prefixes",
        ("position", "offset", "vocabulary_id"),
        columns,
        rows,
        _PREFIX_LIMIT,
    )


def _rational(output_id: str, value: _Ratio) -> OutputValue:
    columns = (
        ColumnSpec(column_id="numerator", value_type="int", unit="1"),
        ColumnSpec(column_id="denominator", value_type="int", unit="1"),
    )
    row = (_number(value[0]), _number(value[1]))
    return _table(output_id, ("numerator", "denominator"), columns, (row,), 1)


def _measure(output_id: str, value: float | None, reason: str | None) -> OutputValue:
    cell = _tagged(value, reason, "nats")
    return _table(
        output_id,
        (output_id,),
        (ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit="nats"),),
        ((cell,),),
        1,
    )


def _outputs(
    observed: tuple[int, ...],
    selected: tuple[int, ...],
    mask: tuple[bool, ...],
    full: _Ratio,
    full_log: float | None,
    full_reason: str | None,
    scored: _Ratio,
    scored_count: int,
    total: float | None,
    total_reason: str | None,
    mean: float | None,
    mean_reason: str | None,
) -> tuple[OutputValue, ...]:
    return (
        _factors(observed, selected, mask),
        _prefixes(observed),
        _rational("full_probability", full),
        _measure("full_log_probability", full_log, full_reason),
        _rational("scored_probability", scored),
        OutputValue(output_id="scored_count", scalar=_number(scored_count, "count")),
        _measure("total_nll", total, total_reason),
        _measure("mean_nll", mean, mean_reason),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == FACTORIZATION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged sequence factorization descriptor is missing")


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
