"""Score entropy, cross-entropy, both KL directions, and one target NLL.

AC-M08, Appendix C section 4, pp. 506-507, and AC-M09 through AC-M11,
section 5, pp. 507-510, are the public references. Figures C.4 and C.5
are pages 508 and 510. Basis-point encoding, caps, reporting order, and
typed positive-infinity evidence are supplementary. Logarithms are natural
and results are in nats. Zero-weight terms are skipped before a logarithm.
There is no smoothing or clipping.
"""

import math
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
from utm_lab.contracts.units import INFORMATION_EXPERIMENT_ID

COMPARISON_TOLERANCE = 1e-12
_IDS = "vocabulary_ids"
_P = "p_masses_bps"
_Q = "q_masses_bps"
_TARGET = "target_id"
_COUNT = "vocabulary_count"
_UNIT = 10_000
_ID_MAX = 65_535
_LENGTH_MAX = 8
_ZERO_Q = "zero_q_support"
_ZERO_P = "zero_p_support"
_ZERO_TARGET = "zero_q_target"
_KNOWN = {_IDS, _P, _Q, _TARGET, _COUNT}


class InformationMeasures(BaseModel):
    """Ordered masses and the natural-log information measures."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vocabulary_ids: tuple[StrictInt, ...]
    p_masses_bps: tuple[StrictInt, ...]
    q_masses_bps: tuple[StrictInt, ...]
    target_id: StrictInt
    entropy_p: StrictFloat
    entropy_q: StrictFloat
    cross_entropy: StrictFloat | None
    forward_kl: StrictFloat | None
    reverse_kl: StrictFloat | None
    target_nll: StrictFloat | None
    zero_q_ids: tuple[StrictInt, ...]
    zero_p_ids: tuple[StrictInt, ...]
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_information_measures(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate both categorical masses before a lease."""
    if set(supplied) - _KNOWN:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    identifiers = _identifiers(supplied.get(_IDS, _MISSING))
    p_masses = _masses(supplied.get(_P, _MISSING), _P)
    q_masses = _masses(supplied.get(_Q, _MISSING), _Q)
    target = _identifier(supplied.get(_TARGET, _MISSING), _TARGET)
    if len(identifiers) != len(p_masses) or len(identifiers) != len(q_masses):
        raise ContractViolation("INVALID_PARAMETER", "vocabulary and mass lists differ in length")
    if sum(p_masses) != _UNIT:
        raise ContractViolation("INVALID_PARAMETER", "p_masses_bps does not total 10000")
    if sum(q_masses) != _UNIT:
        raise ContractViolation("INVALID_PARAMETER", "q_masses_bps does not total 10000")
    if target not in identifiers:
        raise ContractViolation("INVALID_PARAMETER", "target_id is not in the vocabulary")
    _declared(supplied, len(identifiers))
    return _checked(
        experiment,
        {
            _IDS: list(identifiers),
            _P: list(p_masses),
            _Q: list(q_masses),
            _TARGET: target,
            _COUNT: len(identifiers),
        },
    )


def estimate_information_measures(raw: Mapping[str, Any] | None = None) -> InformationMeasures:
    """Resolve one vocabulary, then score its information measures."""
    experiment = _descriptor()
    resolved = resolve_information_measures(experiment, {} if raw is None else raw)
    return evaluate_information_measures(resolved)


def evaluate_information_measures(resolved: Mapping[str, Any]) -> InformationMeasures:
    """Read masses that have already passed validation."""
    identifiers = tuple(int(item) for item in resolved[_IDS])
    p_masses = tuple(int(item) for item in resolved[_P])
    q_masses = tuple(int(item) for item in resolved[_Q])
    target = int(resolved[_TARGET])
    zero_q = tuple(
        identifier
        for identifier, p_mass, q_mass in zip(identifiers, p_masses, q_masses, strict=True)
        if p_mass > 0 and q_mass == 0
    )
    zero_p = tuple(
        identifier
        for identifier, p_mass, q_mass in zip(identifiers, p_masses, q_masses, strict=True)
        if q_mass > 0 and p_mass == 0
    )
    entropy_p = _entropy(p_masses)
    entropy_q = _entropy(q_masses)
    cross = None if zero_q else _cross(p_masses, q_masses)
    forward = None if zero_q else _divergence(p_masses, q_masses)
    reverse = None if zero_p else _divergence(q_masses, p_masses)
    target_mass = q_masses[identifiers.index(target)]
    nll = None if target_mass == 0 else _clean(-math.log(target_mass / _UNIT))
    evidence = information_evidence(
        identifiers,
        p_masses,
        q_masses,
        target,
        entropy_p,
        entropy_q,
        cross,
        forward,
        reverse,
        nll,
        zero_q,
        zero_p,
    )
    return InformationMeasures(
        vocabulary_ids=identifiers,
        p_masses_bps=p_masses,
        q_masses_bps=q_masses,
        target_id=target,
        entropy_p=entropy_p,
        entropy_q=entropy_q,
        cross_entropy=cross,
        forward_kl=forward,
        reverse_kl=reverse,
        target_nll=nll,
        zero_q_ids=zero_q,
        zero_p_ids=zero_p,
        evidence=evidence,
        outputs=_outputs(
            identifiers,
            p_masses,
            q_masses,
            target,
            entropy_p,
            entropy_q,
            cross,
            forward,
            reverse,
            nll,
            zero_q,
            zero_p,
        ),
    )


def information_evidence(
    identifiers: tuple[int, ...],
    p_masses: tuple[int, ...],
    q_masses: tuple[int, ...],
    target: int,
    entropy_p: float,
    entropy_q: float,
    cross: float | None,
    forward: float | None,
    reverse: float | None,
    nll: float | None,
    zero_q: tuple[int, ...],
    zero_p: tuple[int, ...],
) -> str:
    """Join the ordered masses and each information measure."""
    rows = ";".join(
        f"{identifier}:{p_mass}:{q_mass}"
        for identifier, p_mass, q_mass in zip(identifiers, p_masses, q_masses, strict=True)
    )
    target_mass = q_masses[identifiers.index(target)]
    nll_ids = () if target_mass > 0 else (target,)
    return (
        f"{rows}|{target}|{entropy_p}|{entropy_q}|"
        f"{_shown(cross, _reason(_ZERO_Q, zero_q))}|{_shown(forward, _reason(_ZERO_Q, zero_q))}|"
        f"{_shown(reverse, _reason(_ZERO_P, zero_p))}|{_shown(nll, _reason(_ZERO_TARGET, nll_ids))}"
    )


def _entropy(masses: tuple[int, ...]) -> float:
    total = 0.0
    for mass in masses:
        if mass == 0:
            continue
        probability = mass / _UNIT
        total -= probability * math.log(probability)
    return _clean(total)


def _cross(weights: tuple[int, ...], support: tuple[int, ...]) -> float:
    total = 0.0
    for weight, mass in zip(weights, support, strict=True):
        if weight == 0:
            continue
        total -= (weight / _UNIT) * math.log(mass / _UNIT)
    return _clean(total)


def _divergence(weights: tuple[int, ...], support: tuple[int, ...]) -> float:
    total = 0.0
    for weight, mass in zip(weights, support, strict=True):
        if weight == 0:
            continue
        total += (weight / _UNIT) * math.log((weight / _UNIT) / (mass / _UNIT))
    return _clean(total)


def _clean(value: float) -> float:
    if value == 0.0:
        return 0.0
    return value


def _reason(cause: str, identifiers: tuple[int, ...]) -> str | None:
    if not identifiers:
        return None
    shown = ",".join(str(item) for item in identifiers)
    return f"{cause}:{shown}"


def _shown(value: float | None, reason: str | None) -> str:
    if reason is None:
        return str(value)
    return f"+inf:{reason}"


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
    rows = tuple(_identifier(item, _IDS) for item in value)
    if len(rows) != len(set(rows)):
        raise ContractViolation("INVALID_PARAMETER", "vocabulary_ids contains a duplicate")
    return rows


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


def _masses(value: Any, key: str) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a list")
    if len(value) > _LENGTH_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{key} exceeds its bound")
    return tuple(_mass(item, key) for item in value)


def _mass(value: Any, key: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value < 0 or value > _UNIT:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is outside the basis-point domain")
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


def _classes(
    identifiers: tuple[int, ...],
    p_masses: tuple[int, ...],
    q_masses: tuple[int, ...],
) -> OutputValue:
    columns = (
        ColumnSpec(column_id="index", value_type="int", unit="1"),
        ColumnSpec(column_id="vocabulary_id", value_type="int", unit="1"),
        ColumnSpec(column_id="p_mass_bps", value_type="int", unit="bps"),
        ColumnSpec(column_id="q_mass_bps", value_type="int", unit="bps"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="1"),
            ScalarValue(state="finite", value=identifier, unit="1"),
            ScalarValue(state="finite", value=p_mass, unit="bps"),
            ScalarValue(state="finite", value=q_mass, unit="bps"),
        )
        for index, (identifier, p_mass, q_mass) in enumerate(
            zip(identifiers, p_masses, q_masses, strict=True)
        )
    )
    return OutputValue(
        output_id="classes",
        table=TablePayload(
            column_ids=("index", "vocabulary_id", "p_mass_bps", "q_mass_bps"),
            columns=columns,
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=_LENGTH_MAX,
        ),
    )


def _target(value: int) -> OutputValue:
    return OutputValue(
        output_id="target_id",
        scalar=ScalarValue(state="finite", value=value, unit="1"),
    )


def _measure(output_id: str, value: float | None, reason: str | None) -> OutputValue:
    if reason is None:
        cell = ScalarValue(state="finite", value=value, unit="nats")
    else:
        cell = ScalarValue(state="positive_infinity", reason_code=reason, unit="nats")
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit="nats"),),
            rows=((cell,),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _outputs(
    identifiers: tuple[int, ...],
    p_masses: tuple[int, ...],
    q_masses: tuple[int, ...],
    target: int,
    entropy_p: float,
    entropy_q: float,
    cross: float | None,
    forward: float | None,
    reverse: float | None,
    nll: float | None,
    zero_q: tuple[int, ...],
    zero_p: tuple[int, ...],
) -> tuple[OutputValue, ...]:
    target_mass = q_masses[identifiers.index(target)]
    nll_ids = () if target_mass > 0 else (target,)
    zero_q_reason = _reason(_ZERO_Q, zero_q)
    return (
        _classes(identifiers, p_masses, q_masses),
        _target(target),
        _measure("entropy_p", entropy_p, None),
        _measure("entropy_q", entropy_q, None),
        _measure("cross_entropy", cross, zero_q_reason),
        _measure("forward_kl", forward, zero_q_reason),
        _measure("reverse_kl", reverse, _reason(_ZERO_P, zero_p)),
        _measure("target_nll", nll, _reason(_ZERO_TARGET, nll_ids)),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == INFORMATION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged information measures descriptor is missing")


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
