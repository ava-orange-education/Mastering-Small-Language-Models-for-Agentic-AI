"""Evaluate finite set operations on a declared universe.

AA-M02, AA-M03, and AA-M04, Appendix A section 1, pp. 443-447, are the
public references. The integer domain, bounds, and deterministic reporting
order are supplementary.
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
from utm_lab.contracts.units import SETS_EXPERIMENT_ID

_UNIVERSE = "universe_values"
_LEFT = "left_values"
_RIGHT = "right_values"
_UNIVERSE_COUNT = "universe_count"
_LEFT_COUNT = "left_count"
_RIGHT_COUNT = "right_count"
_LIST_MAX = 8
_PRODUCT_MAX = 64
_INT_MIN = -100
_INT_MAX = 100
_Pair = tuple[int, int]


class FiniteSets(BaseModel):
    """Universe-ordered set results and the ordered Cartesian product."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    universe_values: tuple[StrictInt, ...]
    left_values: tuple[StrictInt, ...]
    right_values: tuple[StrictInt, ...]
    union_values: tuple[StrictInt, ...]
    intersection_values: tuple[StrictInt, ...]
    left_minus_right: tuple[StrictInt, ...]
    right_minus_left: tuple[StrictInt, ...]
    left_complement: tuple[StrictInt, ...]
    right_complement: tuple[StrictInt, ...]
    product_pairs: tuple[_Pair, ...]
    left_subset_of_right: StrictInt
    right_subset_of_left: StrictInt
    left_proper_subset_of_right: StrictInt
    right_proper_subset_of_left: StrictInt
    sets_equal: StrictInt
    cardinality_identity: StrictInt
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_finite_sets(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every member of each list before a lease."""
    unknown = set(supplied) - {
        _UNIVERSE,
        _LEFT,
        _RIGHT,
        _UNIVERSE_COUNT,
        _LEFT_COUNT,
        _RIGHT_COUNT,
    }
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    universe = _integers(supplied.get(_UNIVERSE, _MISSING), _UNIVERSE)
    left = _integers(supplied.get(_LEFT, _MISSING), _LEFT)
    right = _integers(supplied.get(_RIGHT, _MISSING), _RIGHT)
    _unique(universe, "universe value")
    _unique(left, "left value")
    _unique(right, "right value")
    _subset(left, set(universe), "left value")
    _subset(right, set(universe), "right value")
    _declared_count(supplied, _UNIVERSE_COUNT, len(universe))
    _declared_count(supplied, _LEFT_COUNT, len(left))
    _declared_count(supplied, _RIGHT_COUNT, len(right))
    return _checked(
        experiment,
        {
            _UNIVERSE: list(universe),
            _LEFT: list(left),
            _RIGHT: list(right),
            _UNIVERSE_COUNT: len(universe),
            _LEFT_COUNT: len(left),
            _RIGHT_COUNT: len(right),
        },
    )


def estimate_finite_sets(raw: Mapping[str, Any] | None = None) -> FiniteSets:
    """Resolve one triple of sets, then evaluate the operations."""
    experiment = _descriptor()
    resolved = resolve_finite_sets(experiment, {} if raw is None else raw)
    return evaluate_finite_sets(resolved)


def evaluate_finite_sets(resolved: Mapping[str, Any]) -> FiniteSets:
    """Evaluate operations for lists that have already passed validation."""
    universe = tuple(int(item) for item in resolved[_UNIVERSE])
    left = frozenset(int(item) for item in resolved[_LEFT])
    right = frozenset(int(item) for item in resolved[_RIGHT])
    left_ordered = tuple(item for item in universe if item in left)
    right_ordered = tuple(item for item in universe if item in right)
    union = tuple(item for item in universe if item in left or item in right)
    intersection = tuple(item for item in universe if item in left and item in right)
    left_minus = tuple(item for item in universe if item in left and item not in right)
    right_minus = tuple(item for item in universe if item in right and item not in left)
    left_complement = tuple(item for item in universe if item not in left)
    right_complement = tuple(item for item in universe if item not in right)
    product = tuple((outer, inner) for outer in left_ordered for inner in right_ordered)
    left_subset = 1 if left <= right else 0
    right_subset = 1 if right <= left else 0
    equal = 1 if left == right else 0
    left_proper = 1 if left_subset and not equal else 0
    right_proper = 1 if right_subset and not equal else 0
    identity = 1 if len(union) == len(left) + len(right) - len(intersection) else 0
    evidence = set_evidence(
        len(universe),
        len(left),
        len(right),
        union,
        intersection,
        left_minus,
        right_minus,
        left_complement,
        right_complement,
        product,
        left_subset,
        right_subset,
        left_proper,
        right_proper,
        equal,
    )
    return FiniteSets(
        universe_values=universe,
        left_values=left_ordered,
        right_values=right_ordered,
        union_values=union,
        intersection_values=intersection,
        left_minus_right=left_minus,
        right_minus_left=right_minus,
        left_complement=left_complement,
        right_complement=right_complement,
        product_pairs=product,
        left_subset_of_right=left_subset,
        right_subset_of_left=right_subset,
        left_proper_subset_of_right=left_proper,
        right_proper_subset_of_left=right_proper,
        sets_equal=equal,
        cardinality_identity=identity,
        evidence=evidence,
        outputs=_outputs(
            len(universe),
            len(left),
            len(right),
            union,
            intersection,
            left_minus,
            right_minus,
            left_complement,
            right_complement,
            product,
            left_subset,
            right_subset,
            left_proper,
            right_proper,
            equal,
        ),
    )


def set_evidence(
    universe_count: int,
    left_count: int,
    right_count: int,
    union: tuple[int, ...],
    intersection: tuple[int, ...],
    left_minus: tuple[int, ...],
    right_minus: tuple[int, ...],
    left_complement: tuple[int, ...],
    right_complement: tuple[int, ...],
    product: tuple[_Pair, ...],
    left_subset: int,
    right_subset: int,
    left_proper: int,
    right_proper: int,
    equal: int,
) -> str:
    """Join the universe-ordered sets, product, and relations."""
    pairs = ";".join(f"{left},{right}" for left, right in product)
    return (
        f"{universe_count}|{left_count}|{right_count}|{len(union)}|{len(intersection)}|"
        f"{len(left_minus)}|{len(right_minus)}|{len(left_complement)}|{len(right_complement)}|"
        f"{len(product)}|{_csv(union)}|{_csv(intersection)}|{_csv(left_minus)}|"
        f"{_csv(right_minus)}|{_csv(left_complement)}|{_csv(right_complement)}|{pairs}|"
        f"{left_subset}|{right_subset}|{left_proper}|{right_proper}|{equal}"
    )


class _Missing:
    pass


_MISSING = _Missing()


def _integers(value: Any, name: str) -> tuple[int, ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a list")
    if len(value) > _LIST_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} exceeds its bound")
    return tuple(_integer(item, name) for item in value)


def _integer(value: Any, name: str) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if value < _INT_MIN or value > _INT_MAX:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the integer domain")
    return value


def _unique(values: tuple[int, ...], name: str) -> None:
    if len(values) != len(set(values)):
        raise ContractViolation("INVALID_PARAMETER", f"duplicate {name}")


def _subset(values: tuple[int, ...], universe: set[int], name: str) -> None:
    for value in values:
        if value not in universe:
            raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the universe")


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


def _csv(values: tuple[int, ...]) -> str:
    return ",".join(str(item) for item in values)


def _flag(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )


def _members(output_id: str, values: tuple[int, ...]) -> OutputValue:
    column = ColumnSpec(column_id=output_id, value_type="int", unit="count")
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=(output_id,),
            columns=(column,),
            rows=tuple((ScalarValue(state="finite", value=item, unit="count"),) for item in values),
            total_count=len(values),
            truncated=False,
            row_limit=_LIST_MAX,
        ),
    )


def _product(pairs: tuple[_Pair, ...]) -> OutputValue:
    columns = (
        ColumnSpec(column_id="product_left", value_type="int", unit="count"),
        ColumnSpec(column_id="product_right", value_type="int", unit="count"),
    )
    rows = tuple(
        (
            ScalarValue(state="finite", value=left, unit="count"),
            ScalarValue(state="finite", value=right, unit="count"),
        )
        for left, right in pairs
    )
    return OutputValue(
        output_id="product",
        table=TablePayload(
            column_ids=("product_left", "product_right"),
            columns=columns,
            rows=rows,
            total_count=len(pairs),
            truncated=False,
            row_limit=_PRODUCT_MAX,
        ),
    )


def _outputs(
    universe_count: int,
    left_count: int,
    right_count: int,
    union: tuple[int, ...],
    intersection: tuple[int, ...],
    left_minus: tuple[int, ...],
    right_minus: tuple[int, ...],
    left_complement: tuple[int, ...],
    right_complement: tuple[int, ...],
    product: tuple[_Pair, ...],
    left_subset: int,
    right_subset: int,
    left_proper: int,
    right_proper: int,
    equal: int,
) -> tuple[OutputValue, ...]:
    return (
        _flag("universe_count", universe_count),
        _flag("left_count", left_count),
        _flag("right_count", right_count),
        _flag("union_count", len(union)),
        _flag("intersection_count", len(intersection)),
        _flag("left_minus_right_count", len(left_minus)),
        _flag("right_minus_left_count", len(right_minus)),
        _flag("left_complement_count", len(left_complement)),
        _flag("right_complement_count", len(right_complement)),
        _flag("product_count", len(product)),
        _members("union", union),
        _members("intersection", intersection),
        _members("left_minus_right", left_minus),
        _members("right_minus_left", right_minus),
        _members("left_complement", left_complement),
        _members("right_complement", right_complement),
        _product(product),
        _flag("left_subset_of_right", left_subset),
        _flag("right_subset_of_left", right_subset),
        _flag("left_proper_subset_of_right", left_proper),
        _flag("right_proper_subset_of_left", right_proper),
        _flag("sets_equal", equal),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == SETS_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged finite set descriptor is missing")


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
