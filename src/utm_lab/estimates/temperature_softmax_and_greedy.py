"""Normalize integer logits at a positive temperature and select greedily.

AC-M12 through AC-M14, Appendix C sections 6-7, pp. 510-512, and Figure
C.6, p. 512, are the public references. Input caps, thousandth-unit
temperature encoding, binary64 underflow evidence, and first-declared
greedy tie-breaking are supplementary. The stable shifted log-softmax is
reused. This experiment does not sample.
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
from utm_lab.contracts.units import SOFTMAX_EXPERIMENT_ID
from utm_lab.estimates.causal_nll import _row

COMPARISON_TOLERANCE = 1e-12
_IDS = "vocabulary_ids"
_LOGITS = "logits"
_TEMPERATURE = "temperature_milli"
_COUNT = "vocabulary_count"
_ID_MAX = 65_535
_LOGIT_MAX = 1000
_LENGTH_MAX = 8
_TEMPERATURE_MAX = 10_000
_KNOWN = {_IDS, _LOGITS, _TEMPERATURE, _COUNT}


class TemperatureSoftmax(BaseModel):
    """Ordered probabilities, log probabilities, and the greedy choice."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vocabulary_ids: tuple[StrictInt, ...]
    logits: tuple[StrictInt, ...]
    temperature_milli: StrictInt
    temperature: StrictFloat
    probabilities: tuple[StrictFloat, ...]
    log_probabilities: tuple[StrictFloat, ...]
    argmax_ids: tuple[StrictInt, ...]
    greedy_id: StrictInt
    underflow_ids: tuple[StrictInt, ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_temperature_softmax(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the logits and temperature before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    identifiers = _identifiers(supplied.get(_IDS, _MISSING))
    logits = _logits(supplied.get(_LOGITS, _MISSING))
    temperature_milli = _temperature(supplied.get(_TEMPERATURE, _MISSING))
    if len(identifiers) != len(logits):
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids and logits differ in length")
    _declared(supplied, len(identifiers))
    return _checked(
        experiment,
        {
            _IDS: list(identifiers),
            _LOGITS: list(logits),
            _TEMPERATURE: temperature_milli,
            _COUNT: len(identifiers),
        },
    )


def estimate_temperature_softmax(raw: Mapping[str, Any] | None = None) -> TemperatureSoftmax:
    """Resolve one logit row, then normalize and select it."""
    experiment = _descriptor()
    resolved = resolve_temperature_softmax(experiment, {} if raw is None else raw)
    return evaluate_temperature_softmax(resolved)


def evaluate_temperature_softmax(resolved: Mapping[str, Any]) -> TemperatureSoftmax:
    """Read logits that have already passed validation."""
    identifiers = tuple(int(item) for item in resolved[_IDS])
    logits = tuple(int(item) for item in resolved[_LOGITS])
    temperature_milli = int(resolved[_TEMPERATURE])
    temperature = temperature_milli / 1000
    scored = _row(tuple(logit / temperature for logit in logits))
    probabilities = tuple(float(item) for item in scored[0])
    log_probabilities = tuple(float(item) for item in scored[1])
    peak = max(logits)
    argmax_ids = tuple(identifier for identifier, logit in zip(identifiers, logits, strict=True) if logit == peak)
    underflow_ids = tuple(
        identifier
        for identifier, probability in zip(identifiers, probabilities, strict=True)
        if probability == 0.0
    )
    evidence = softmax_evidence(
        identifiers,
        logits,
        temperature,
        probabilities,
        log_probabilities,
        argmax_ids,
        underflow_ids,
    )
    return TemperatureSoftmax(
        vocabulary_ids=identifiers,
        logits=logits,
        temperature_milli=temperature_milli,
        temperature=temperature,
        probabilities=probabilities,
        log_probabilities=log_probabilities,
        argmax_ids=argmax_ids,
        greedy_id=argmax_ids[0],
        underflow_ids=underflow_ids,
        evidence=evidence,
        outputs=_outputs(
            identifiers,
            logits,
            temperature,
            probabilities,
            log_probabilities,
            argmax_ids,
            underflow_ids,
        ),
    )


def softmax_evidence(
    identifiers: tuple[int, ...],
    logits: tuple[int, ...],
    temperature: float,
    probabilities: tuple[float, ...],
    log_probabilities: tuple[float, ...],
    argmax_ids: tuple[int, ...],
    underflow_ids: tuple[int, ...],
) -> str:
    """Join the ordered logits, probabilities, greedy choice, and underflow IDs."""
    pairs = ";".join(
        f"{identifier}:{logit}" for identifier, logit in zip(identifiers, logits, strict=True)
    )
    shown_probabilities = ";".join(str(item) for item in probabilities)
    shown_logs = ";".join(str(item) for item in log_probabilities)
    return (
        f"{pairs}|{temperature}|{shown_probabilities}|{shown_logs}|"
        f"{_ids(argmax_ids)}|{argmax_ids[0]}|{_ids(underflow_ids)}"
    )


def _ids(values: tuple[int, ...]) -> str:
    if not values:
        return "empty"
    return ",".join(str(item) for item in values)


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
    rows = tuple(_identifier(item) for item in value)
    if len(rows) != len(set(rows)):
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids contains a duplicate")
    return rows


def _identifier(value: Any) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids requires an int")
    if value < 0 or value > _ID_MAX:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids is outside the identifier domain")
    return value


def _logits(value: Any) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "logits is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "logits rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "logits requires a list")
    if len(value) > _LENGTH_MAX:
        raise ContractViolation("INVALID_PARAMETER", "logits exceeds its bound")
    return tuple(_logit(item) for item in value)


def _logit(value: Any) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "logits rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "logits requires an int")
    if value < -_LOGIT_MAX or value > _LOGIT_MAX:
        raise ContractViolation("INVALID_PARAMETER", "logits is outside the logit domain")
    return value


def _temperature(value: Any) -> int:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "temperature_milli is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "temperature_milli rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "temperature_milli requires an int")
    if value == 0:
        raise ContractViolation("INVALID_PARAMETER", "temperature_milli rejects zero")
    if value < 1 or value > _TEMPERATURE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "temperature_milli is outside the temperature domain")
    return value


def _declared(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_count requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_count does not match the vocabulary")


def _number(value: int) -> ScalarValue:
    return ScalarValue(state="finite", value=value, unit="1")


def _real(value: float) -> ScalarValue:
    return ScalarValue(state="finite", value=value, unit="1")


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    columns: tuple[ColumnSpec, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=column_ids,
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_LENGTH_MAX,
        ),
    )


def _logit_table(identifiers: tuple[int, ...], logits: tuple[int, ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="index", value_type="int", unit="1"),
        ColumnSpec(column_id="vocabulary_id", value_type="int", unit="1"),
        ColumnSpec(column_id="logit", value_type="int", unit="1"),
    )
    rows = tuple(
        (_number(index), _number(identifier), _number(logit))
        for index, (identifier, logit) in enumerate(zip(identifiers, logits, strict=True))
    )
    return _table("logits", ("index", "vocabulary_id", "logit"), columns, rows)


def _value_table(
    output_id: str,
    column_id: str,
    identifiers: tuple[int, ...],
    values: tuple[float, ...],
) -> OutputValue:
    columns = (
        ColumnSpec(column_id="index", value_type="int", unit="1"),
        ColumnSpec(column_id="vocabulary_id", value_type="int", unit="1"),
        ColumnSpec(column_id=column_id, value_type="finite_float", unit="1"),
    )
    rows = tuple(
        (_number(index), _number(identifier), _real(value))
        for index, (identifier, value) in enumerate(zip(identifiers, values, strict=True))
    )
    return _table(output_id, ("index", "vocabulary_id", column_id), columns, rows)


def _id_table(output_id: str, identifiers: tuple[int, ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="index", value_type="int", unit="1"),
        ColumnSpec(column_id="vocabulary_id", value_type="int", unit="1"),
    )
    rows = tuple(
        (_number(index), _number(identifier))
        for index, identifier in enumerate(identifiers)
    )
    return _table(output_id, ("index", "vocabulary_id"), columns, rows)


def _outputs(
    identifiers: tuple[int, ...],
    logits: tuple[int, ...],
    temperature: float,
    probabilities: tuple[float, ...],
    log_probabilities: tuple[float, ...],
    argmax_ids: tuple[int, ...],
    underflow_ids: tuple[int, ...],
) -> tuple[OutputValue, ...]:
    return (
        _logit_table(identifiers, logits),
        OutputValue(
            output_id="temperature",
            scalar=ScalarValue(state="finite", value=temperature, unit="1"),
        ),
        _value_table("probabilities", "probability", identifiers, probabilities),
        _value_table("log_probabilities", "log_probability", identifiers, log_probabilities),
        _id_table("argmax_ids", argmax_ids),
        OutputValue(
            output_id="greedy_id",
            scalar=ScalarValue(state="finite", value=argmax_ids[0], unit="1"),
        ),
        _id_table("underflow_ids", underflow_ids),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == SOFTMAX_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged temperature softmax descriptor is missing")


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
