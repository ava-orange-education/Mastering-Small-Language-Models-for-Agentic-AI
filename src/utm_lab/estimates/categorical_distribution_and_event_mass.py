"""Evaluate a supplied categorical distribution and one event.

AC-M02, Appendix C section 1, pp. 500-502, and Figure C.1, p. 502, are
the public references. Basis-point encoding, caps, event aggregation,
and evidence ordering are supplementary. The diagnostic does not sample,
condition, or normalize.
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
from utm_lab.contracts.units import CATEGORICAL_EXPERIMENT_ID

_IDS = "vocabulary_ids"
_MASSES = "masses_bps"
_TARGET = "target_id"
_EVENT = "event_ids"
_COUNT = "vocabulary_count"
_UNIT = 10_000
_ID_MAX = 65_535
_LENGTH_MAX = 8
_KNOWN = {_IDS, _MASSES, _TARGET, _EVENT, _COUNT}


class CategoricalMass(BaseModel):
    """Ordered basis-point masses for one target and one event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vocabulary_ids: tuple[StrictInt, ...]
    masses_bps: tuple[StrictInt, ...]
    target_id: StrictInt
    target_mass_bps: StrictInt
    event_ids: tuple[StrictInt, ...]
    complement_ids: tuple[StrictInt, ...]
    event_mass_bps: StrictInt
    complement_mass_bps: StrictInt
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_categorical_mass(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the supplied distribution before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    identifiers = _identifiers(supplied.get(_IDS, _MISSING))
    masses = _masses(supplied.get(_MASSES, _MISSING))
    target = _identifier(supplied.get(_TARGET, _MISSING), _TARGET)
    event = _event(supplied.get(_EVENT, _MISSING))
    if len(identifiers) != len(masses):
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids and masses_bps differ in length")
    if sum(masses) != _UNIT:
        raise ContractViolation("INVALID_PARAMETER", "masses_bps does not total 10000")
    if target not in identifiers:
        raise ContractViolation("INVALID_PARAMETER", "target_id is not in the vocabulary")
    unknown = [item for item in event if item not in identifiers]
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "event_ids contains an unknown id")
    _declared(supplied, len(identifiers))
    return _checked(
        experiment,
        {
            _IDS: list(identifiers),
            _MASSES: list(masses),
            _TARGET: target,
            _EVENT: list(event),
            _COUNT: len(identifiers),
        },
    )


def estimate_categorical_mass(raw: Mapping[str, Any] | None = None) -> CategoricalMass:
    """Resolve one distribution, then read its target and event."""
    experiment = _descriptor()
    resolved = resolve_categorical_mass(experiment, {} if raw is None else raw)
    return evaluate_categorical_mass(resolved)


def evaluate_categorical_mass(resolved: Mapping[str, Any]) -> CategoricalMass:
    """Read a distribution that has already passed validation."""
    identifiers = tuple(int(item) for item in resolved[_IDS])
    masses = tuple(int(item) for item in resolved[_MASSES])
    target = int(resolved[_TARGET])
    selected = {int(item) for item in resolved[_EVENT]}
    lookup = dict(zip(identifiers, masses, strict=True))
    event = tuple(item for item in identifiers if item in selected)
    complement = tuple(item for item in identifiers if item not in selected)
    event_mass = sum(lookup[item] for item in event)
    complement_mass = sum(lookup[item] for item in complement)
    evidence = categorical_evidence(
        identifiers,
        masses,
        target,
        lookup[target],
        event,
        event_mass,
        complement,
        complement_mass,
    )
    return CategoricalMass(
        vocabulary_ids=identifiers,
        masses_bps=masses,
        target_id=target,
        target_mass_bps=lookup[target],
        event_ids=event,
        complement_ids=complement,
        event_mass_bps=event_mass,
        complement_mass_bps=complement_mass,
        evidence=evidence,
        outputs=_outputs(
            identifiers,
            masses,
            target,
            lookup[target],
            event,
            complement,
            event_mass,
            complement_mass,
        ),
    )


def categorical_evidence(
    identifiers: tuple[int, ...],
    masses: tuple[int, ...],
    target: int,
    target_mass: int,
    event: tuple[int, ...],
    event_mass: int,
    complement: tuple[int, ...],
    complement_mass: int,
) -> str:
    """Join the ordered distribution, target, event, and complement."""
    rows = ";".join(
        f"{identifier}:{mass}/{_UNIT}" for identifier, mass in zip(identifiers, masses, strict=True)
    )
    return (
        f"{rows}|{target}|{target_mass}/{_UNIT}|{_ids(event)}|{event_mass}/{_UNIT}|"
        f"{_ids(complement)}|{complement_mass}/{_UNIT}"
    )


def _ids(values: tuple[int, ...]) -> str:
    if not values:
        return "empty"
    return ",".join(str(item) for item in values)


class _Missing:
    pass


_MISSING = _Missing()


def _identifiers(value: Any) -> tuple[int, ...]:
    rows = _id_list(value, _IDS, empty_ok=False)
    if len(rows) != len(set(rows)):
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids contains a duplicate")
    return rows


def _event(value: Any) -> tuple[int, ...]:
    rows = _id_list(value, _EVENT, empty_ok=True)
    if len(rows) != len(set(rows)):
        raise ContractViolation("INVALID_PARAMETER", "event_ids contains a duplicate")
    return rows


def _id_list(value: Any, key: str, *, empty_ok: bool) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a list")
    if len(value) == 0 and not empty_ok:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects an empty list")
    if len(value) > _LENGTH_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds its bound")
    return tuple(_identifier(item, key) for item in value)


def _identifier(value: Any, key: str) -> int:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0 or value > _ID_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the identifier domain")
    return value


def _masses(value: Any) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "masses_bps is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "masses_bps rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "masses_bps requires a list")
    if len(value) > _LENGTH_MAX:
        raise ContractViolation("INVALID_PARAMETER", "masses_bps exceeds its bound")
    return tuple(_mass(item) for item in value)


def _mass(value: Any) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "masses_bps rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "masses_bps requires an int")
    if value < 0 or value > _UNIT:
        raise ContractViolation("INVALID_PARAMETER", "masses_bps is outside the basis-point domain")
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


def _exact(output_id: str, value: int, unit: str = "bps") -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit=unit),
    )


def _distribution(identifiers: tuple[int, ...], masses: tuple[int, ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="index", value_type="int", unit="1"),
        ColumnSpec(column_id="vocabulary_id", value_type="int", unit="1"),
        ColumnSpec(column_id="mass_bps", value_type="int", unit="bps"),
        ColumnSpec(column_id="probability_numerator", value_type="int", unit="bps"),
        ColumnSpec(column_id="probability_denominator", value_type="int", unit="bps"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="1"),
            ScalarValue(state="finite", value=identifier, unit="1"),
            ScalarValue(state="finite", value=mass, unit="bps"),
            ScalarValue(state="finite", value=mass, unit="bps"),
            ScalarValue(state="finite", value=_UNIT, unit="bps"),
        )
        for index, (identifier, mass) in enumerate(zip(identifiers, masses, strict=True))
    )
    return OutputValue(
        output_id="distribution",
        table=TablePayload(
            column_ids=(
                "index",
                "vocabulary_id",
                "mass_bps",
                "probability_numerator",
                "probability_denominator",
            ),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_LENGTH_MAX,
        ),
    )


def _id_table(output_id: str, identifiers: tuple[int, ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="index", value_type="int", unit="1"),
        ColumnSpec(column_id="vocabulary_id", value_type="int", unit="1"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="1"),
            ScalarValue(state="finite", value=identifier, unit="1"),
        )
        for index, identifier in enumerate(identifiers)
    )
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=("index", "vocabulary_id"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_LENGTH_MAX,
        ),
    )


def _outputs(
    identifiers: tuple[int, ...],
    masses: tuple[int, ...],
    target: int,
    target_mass: int,
    event: tuple[int, ...],
    complement: tuple[int, ...],
    event_mass: int,
    complement_mass: int,
) -> tuple[OutputValue, ...]:
    return (
        _distribution(identifiers, masses),
        _exact("target_id", target, "1"),
        _exact("target_mass_bps", target_mass),
        _id_table("event_ids", event),
        _id_table("complement_ids", complement),
        _exact("event_mass_bps", event_mass),
        _exact("complement_mass_bps", complement_mass),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == CATEGORICAL_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged categorical mass descriptor is missing")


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
