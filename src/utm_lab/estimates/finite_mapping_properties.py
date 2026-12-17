"""Classify a finite relation on declared domain and codomain sets.

AA-M05 and AA-M06, Appendix A section 2, pp. 447-452, and Figures A.2-A.5,
pp. 448-451, are the public references. The strict input bounds, ordered
reporting, and typed unavailable outcomes are supplementary.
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
from utm_lab.contracts.units import MAPPING_EXPERIMENT_ID

_DOMAIN = "domain_ids"
_CODOMAIN = "codomain_ids"
_PAIRS = "pairs"
_DOMAIN_COUNT = "domain_count"
_CODOMAIN_COUNT = "codomain_count"
_PAIR_COUNT = "pair_count"
_ROW_KEYS = ("domain_id", "codomain_id")
_SET_MAX = 8
_PAIR_MAX = 16
_ID_MAX = 16
_NOT_FUNCTION = "not_a_function"
_NOT_BIJECTION = "not_a_bijection"
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)
_Pair = tuple[str, str]


class FiniteMapping(BaseModel):
    """Ordered relation counts and the function properties that apply."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    domain_ids: tuple[StrictStr, ...]
    codomain_ids: tuple[StrictStr, ...]
    pairs: tuple[_Pair, ...]
    outgoing: tuple[StrictInt, ...]
    incoming: tuple[StrictInt, ...]
    image_ids: tuple[StrictStr, ...]
    is_total: StrictInt
    is_single_valued: StrictInt
    is_function: StrictInt
    injective: StrictInt | None
    surjective: StrictInt | None
    bijective: StrictInt | None
    inverse_pairs: tuple[_Pair, ...] | None
    round_trip: StrictInt
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_finite_mapping(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every declared member and relation row before a lease."""
    unknown = set(supplied) - {
        _DOMAIN,
        _CODOMAIN,
        _PAIRS,
        _DOMAIN_COUNT,
        _CODOMAIN_COUNT,
        _PAIR_COUNT,
    }
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    domain = _members(supplied.get(_DOMAIN, _MISSING), _DOMAIN)
    codomain = _members(supplied.get(_CODOMAIN, _MISSING), _CODOMAIN)
    pairs = _pair_rows(supplied.get(_PAIRS, _MISSING))
    _unique(domain, "domain id")
    _unique(codomain, "codomain id")
    _endpoints(pairs, set(domain), set(codomain))
    distinct = _distinct(pairs)
    _declared_count(supplied, _DOMAIN_COUNT, len(domain))
    _declared_count(supplied, _CODOMAIN_COUNT, len(codomain))
    _declared_count(supplied, _PAIR_COUNT, len(distinct))
    return _checked(
        experiment,
        {
            _DOMAIN: list(domain),
            _CODOMAIN: list(codomain),
            _PAIRS: [[left, right] for left, right in distinct],
            _DOMAIN_COUNT: len(domain),
            _CODOMAIN_COUNT: len(codomain),
            _PAIR_COUNT: len(distinct),
        },
    )


def estimate_finite_mapping(raw: Mapping[str, Any] | None = None) -> FiniteMapping:
    """Resolve one relation, then classify it."""
    experiment = _descriptor()
    resolved = resolve_finite_mapping(experiment, {} if raw is None else raw)
    return evaluate_finite_mapping(resolved)


def evaluate_finite_mapping(resolved: Mapping[str, Any]) -> FiniteMapping:
    """Classify a relation that has already passed validation."""
    domain = tuple(str(item) for item in resolved[_DOMAIN])
    codomain = tuple(str(item) for item in resolved[_CODOMAIN])
    pairs = tuple((str(row[0]), str(row[1])) for row in resolved[_PAIRS])
    outgoing_map = {item: 0 for item in domain}
    incoming_map = {item: 0 for item in codomain}
    forward: dict[str, str] = {}
    backward: dict[str, str] = {}
    for left, right in pairs:
        outgoing_map[left] += 1
        incoming_map[right] += 1
        forward.setdefault(left, right)
        backward.setdefault(right, left)
    outgoing = tuple(outgoing_map[item] for item in domain)
    incoming = tuple(incoming_map[item] for item in codomain)
    image = tuple(item for item in codomain if incoming_map[item] > 0)
    total = all(count > 0 for count in outgoing)
    single = all(count <= 1 for count in outgoing)
    function = 1 if total and single else 0
    if function:
        injective = 1 if all(count <= 1 for count in incoming) else 0
        surjective = 1 if all(count > 0 for count in incoming) else 0
        bijective = 1 if injective and surjective else 0
    else:
        injective = None
        surjective = None
        bijective = None
    if bijective:
        inverse = tuple((item, backward[item]) for item in codomain)
        round_trip = _round_trip(domain, codomain, forward, backward)
    else:
        inverse = None
        round_trip = 1
    evidence = mapping_evidence(
        domain,
        codomain,
        pairs,
        outgoing,
        incoming,
        image,
        total,
        single,
        function,
        injective,
        surjective,
        bijective,
        inverse,
    )
    return FiniteMapping(
        domain_ids=domain,
        codomain_ids=codomain,
        pairs=pairs,
        outgoing=outgoing,
        incoming=incoming,
        image_ids=image,
        is_total=1 if total else 0,
        is_single_valued=1 if single else 0,
        is_function=function,
        injective=injective,
        surjective=surjective,
        bijective=bijective,
        inverse_pairs=inverse,
        round_trip=round_trip,
        evidence=evidence,
        outputs=_outputs(
            len(pairs),
            outgoing,
            incoming,
            image,
            codomain,
            1 if total else 0,
            1 if single else 0,
            function,
            injective,
            surjective,
            bijective,
            inverse,
        ),
    )


def mapping_evidence(
    domain: tuple[str, ...],
    codomain: tuple[str, ...],
    pairs: tuple[_Pair, ...],
    outgoing: tuple[int, ...],
    incoming: tuple[int, ...],
    image: tuple[str, ...],
    total: bool,
    single: bool,
    function: int,
    injective: int | None,
    surjective: int | None,
    bijective: int | None,
    inverse: tuple[_Pair, ...] | None,
) -> str:
    """Join the ordered counts, flags, and any inverse."""
    shown = _NOT_FUNCTION if injective is None else f"{injective}|{surjective}|{bijective}"
    if inverse is None:
        inverse_text = "absent"
    elif not inverse:
        inverse_text = "empty"
    else:
        inverse_text = ";".join(f"{left},{right}" for left, right in inverse)
    outgoing_text = ";".join(f"{item}:{count}" for item, count in zip(domain, outgoing, strict=True))
    incoming_text = ";".join(
        f"{item}:{count}" for item, count in zip(codomain, incoming, strict=True)
    )
    return (
        f"{len(domain)}|{len(codomain)}|{len(pairs)}|{1 if total else 0}|{1 if single else 0}|"
        f"{function}|{shown}|{inverse_text}|{outgoing_text}|{incoming_text}|"
        f"{','.join(image)}|{';'.join(f'{left},{right}' for left, right in pairs)}"
    )


def _round_trip(
    domain: tuple[str, ...],
    codomain: tuple[str, ...],
    forward: dict[str, str],
    backward: dict[str, str],
) -> int:
    domain_ok = all(backward[forward[item]] == item for item in domain)
    codomain_ok = all(forward[backward[item]] == item for item in codomain)
    return 1 if domain_ok and codomain_ok else 0


class _Missing:
    pass


_MISSING = _Missing()


def _members(value: Any, name: str) -> tuple[str, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a list")
    if len(value) > _SET_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} exceeds its bound")
    return tuple(_identifier(item, name) for item in value)


def _pair_rows(value: Any) -> tuple[_Pair, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "pairs is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "pairs rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "pairs requires a list")
    if len(value) > _PAIR_MAX:
        raise ContractViolation("INVALID_PARAMETER", "pairs exceeds its bound")
    return tuple(_pair(item) for item in value)


def _pair(value: Any) -> _Pair:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "pairs contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"pairs.{missing} is required")
        return (
            _identifier(value["domain_id"], "domain_id"),
            _identifier(value["codomain_id"], "codomain_id"),
        )
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise ContractViolation("INVALID_PARAMETER", "pairs rows require two fields")
    return (_identifier(value[0], "domain_id"), _identifier(value[1], "codomain_id"))


def _unique(values: tuple[str, ...], name: str) -> None:
    if len(values) != len(set(values)):
        raise ContractViolation("INVALID_PARAMETER", f"duplicate {name}")


def _endpoints(pairs: tuple[_Pair, ...], domain: set[str], codomain: set[str]) -> None:
    for left, right in pairs:
        if left not in domain:
            raise ContractViolation("INVALID_PARAMETER", "unknown domain id")
        if right not in codomain:
            raise ContractViolation("INVALID_PARAMETER", "unknown codomain id")


def _distinct(pairs: tuple[_Pair, ...]) -> tuple[_Pair, ...]:
    seen: set[_Pair] = set()
    kept: list[_Pair] = []
    for pair in pairs:
        if pair in seen:
            continue
        seen.add(pair)
        kept.append(pair)
    return tuple(kept)


def _identifier(value: Any, name: str) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{name} must be 1 to 16 characters from A-Za-z0-9_-",
        )
    return value


def _declared_count(supplied: Mapping[str, Any], key: str, count: int) -> None:
    if key not in supplied:
        return
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", f"{key} does not match the supplied rows")


def _flag(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _counts(output_id: str, values: tuple[int, ...]) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="int", unit="count"),),
            rows=tuple(
                (ScalarValue(state="finite", value=value, unit="count"),) for value in values
            ),
            total_count=len(values),
            truncated=False,
            row_limit=_SET_MAX,
        ),
    )


def _property(output_id: str, value: int | None) -> OutputValue:
    if value is None:
        cell = ScalarValue(state="unavailable", reason_code=_NOT_FUNCTION, unit="count")
    else:
        cell = ScalarValue(state="finite", value=value, unit="count")
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(ColumnSpec(column_id=output_id, value_type="tagged_scalar", unit="count"),),
            rows=((cell,),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _inverse_count(inverse: tuple[_Pair, ...] | None) -> OutputValue:
    if inverse is None:
        cell = ScalarValue(state="unavailable", reason_code=_NOT_BIJECTION, unit="count")
    else:
        cell = ScalarValue(state="finite", value=len(inverse), unit="count")
    return OutputValue(
        output_id="inverse_count",
        table=TablePayload(
            column_ids=("inverse_count",),
            columns=(
                ColumnSpec(column_id="inverse_count", value_type="tagged_scalar", unit="count"),
            ),
            rows=((cell,),),
            total_count=1,
            truncated=False,
            row_limit=1,
        ),
    )


def _outputs(
    pair_count: int,
    outgoing: tuple[int, ...],
    incoming: tuple[int, ...],
    image: tuple[str, ...],
    codomain: tuple[str, ...],
    total: int,
    single: int,
    function: int,
    injective: int | None,
    surjective: int | None,
    bijective: int | None,
    inverse: tuple[_Pair, ...] | None,
) -> tuple[OutputValue, ...]:
    image_names = set(image)
    image_flags = tuple(1 if item in image_names else 0 for item in codomain)
    return (
        _flag("domain_count", len(outgoing)),
        _flag("codomain_count", len(incoming)),
        _flag("pair_count", pair_count),
        _counts("outgoing", outgoing),
        _counts("incoming", incoming),
        _counts("image", image_flags),
        _flag("is_total", total),
        _flag("is_single_valued", single),
        _flag("is_function", function),
        _property("injective", injective),
        _property("surjective", surjective),
        _property("bijective", bijective),
        _inverse_count(inverse),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == MAPPING_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged finite mapping descriptor is missing")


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
