"""Budgeted prefix context packing over caller-supplied costs.

C11-A13 and Code 11.3.py, p. 272, are the public references. Caller-supplied
additive costs and structured accounting are supplementary. Items stay in
caller order, and the first overflow omits that item and the remaining suffix.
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
from utm_lab.contracts.units import PREFIX_EXPERIMENT_ID

_MAX_BUDGET = 32
_MAX_ITEMS = 4
_MAX_ID = 8
_MAX_ITEM = 16
_MAX_AGGREGATE = 36
_MAX_WORK = 60
_MAX_SERIAL = 20
_TABLE_ROW_LIMIT = 16
_SUPPLIED_KEYS = (
    "total_budget",
    "generation_reserve",
    "mandatory_prompt_cost",
    "evidence_ids",
    "evidence_costs",
)


class PackedPrefix(BaseModel):
    """Selected prefix, omitted suffix, and the first overflow when present."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    selected_ids: tuple[str, ...]
    omitted_ids: tuple[str, ...]
    first_overflow_id: StrictStr | None


class PrefixPackingResult(BaseModel):
    """Exact integer accounting for one caller-ordered prefix."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_budget: StrictInt
    generation_reserve: StrictInt
    mandatory_prompt_cost: StrictInt
    evidence_ids: tuple[str, ...]
    evidence_costs: tuple[int, ...]
    prompt_limit: StrictInt
    selected_ids: tuple[str, ...]
    omitted_ids: tuple[str, ...]
    first_overflow_id: StrictStr | None
    evidence_cost: StrictInt
    used_prompt_cost: StrictInt
    unused_prompt_capacity: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_prefix_packing(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every evidence item and the derived bounds before packing."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    total_budget = _positive_budget(supplied)
    generation_reserve = _reserve(supplied, total_budget)
    mandatory = _mandatory(supplied)
    evidence_ids, evidence_costs = _evidence(supplied)
    prompt_limit = total_budget - generation_reserve
    if mandatory > prompt_limit:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "mandatory prompt cost exceeds the prompt limit",
        )
    _resource_bounds(total_budget, generation_reserve, mandatory, evidence_ids, evidence_costs)
    return _checked(
        experiment,
        {
            "total_budget": total_budget,
            "generation_reserve": generation_reserve,
            "mandatory_prompt_cost": mandatory,
            "evidence_ids": evidence_ids,
            "evidence_costs": evidence_costs,
        },
    )


def estimate_prefix_packing(raw: Mapping[str, Any] | None = None) -> PrefixPackingResult:
    """Resolve one request, then pack its caller-ordered prefix."""
    experiment = _descriptor()
    resolved = resolve_prefix_packing(experiment, {} if raw is None else raw)
    packed = pack_prefix(
        resolved["mandatory_prompt_cost"],
        resolved["total_budget"] - resolved["generation_reserve"],
        resolved["evidence_ids"],
        resolved["evidence_costs"],
    )
    return _assemble(resolved, packed)


def pack_prefix(
    mandatory_prompt_cost: int,
    prompt_limit: int,
    evidence_ids: Sequence[str],
    evidence_costs: Sequence[int],
) -> PackedPrefix:
    """Accept a caller-ordered prefix and stop at the first overflow."""
    used = mandatory_prompt_cost
    selected: list[str] = []
    omitted: list[str] = []
    overflow: str | None = None
    stopped = False
    for evidence_id, cost in zip(evidence_ids, evidence_costs, strict=True):
        if stopped or used + cost > prompt_limit:
            if overflow is None:
                overflow = evidence_id
            stopped = True
            omitted.append(evidence_id)
            continue
        selected.append(evidence_id)
        used += cost
    return PackedPrefix(
        selected_ids=tuple(selected),
        omitted_ids=tuple(omitted),
        first_overflow_id=overflow,
    )


def _assemble(resolved: Mapping[str, Any], packed: PackedPrefix) -> PrefixPackingResult:
    total_budget = resolved["total_budget"]
    generation_reserve = resolved["generation_reserve"]
    mandatory = resolved["mandatory_prompt_cost"]
    evidence_ids = tuple(resolved["evidence_ids"])
    evidence_costs = tuple(resolved["evidence_costs"])
    prompt_limit = total_budget - generation_reserve
    costs = dict(zip(evidence_ids, evidence_costs, strict=True))
    evidence_cost = sum(costs[evidence_id] for evidence_id in packed.selected_ids)
    used = mandatory + evidence_cost
    unused = prompt_limit - used
    if used + generation_reserve > total_budget:
        raise ContractViolation("OUTPUT_CONTRACT", "packed prefix exceeds the total budget")
    if packed.selected_ids + packed.omitted_ids != evidence_ids:
        raise ContractViolation("OUTPUT_CONTRACT", "packed ids do not preserve caller order")
    return PrefixPackingResult(
        total_budget=total_budget,
        generation_reserve=generation_reserve,
        mandatory_prompt_cost=mandatory,
        evidence_ids=evidence_ids,
        evidence_costs=evidence_costs,
        prompt_limit=prompt_limit,
        selected_ids=packed.selected_ids,
        omitted_ids=packed.omitted_ids,
        first_overflow_id=packed.first_overflow_id,
        evidence_cost=evidence_cost,
        used_prompt_cost=used,
        unused_prompt_capacity=unused,
        outputs=_outputs(packed, prompt_limit, used, evidence_cost, unused, generation_reserve),
    )


def _resource_bounds(
    total_budget: int,
    generation_reserve: int,
    mandatory: int,
    evidence_ids: tuple[str, ...],
    evidence_costs: tuple[int, ...],
) -> None:
    aggregate = mandatory + sum(evidence_costs)
    if aggregate > _MAX_AGGREGATE:
        raise ContractViolation("INVALID_PARAMETER", "aggregate cost exceeds the declared bound")
    work = total_budget + generation_reserve + mandatory + sum(evidence_costs)
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "arithmetic work exceeds the declared bound")
    serial = len(evidence_ids) + sum(len(evidence_id) for evidence_id in evidence_ids)
    if serial > _MAX_SERIAL:
        raise ContractViolation("INVALID_PARAMETER", "serialized packing output exceeds the declared bound")


def _positive_budget(supplied: Mapping[str, Any]) -> int:
    value = _required_int(supplied, "total_budget")
    if value < 1:
        raise ContractViolation("INVALID_PARAMETER", "total budget must be positive")
    if value > _MAX_BUDGET:
        raise ContractViolation("INVALID_PARAMETER", "total budget exceeds the declared bound")
    return value


def _reserve(supplied: Mapping[str, Any], total_budget: int) -> int:
    value = _required_int(supplied, "generation_reserve")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", "generation reserve must be nonnegative")
    if value >= total_budget:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "generation reserve must be below the total budget",
        )
    return value


def _mandatory(supplied: Mapping[str, Any]) -> int:
    value = _required_int(supplied, "mandatory_prompt_cost")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", "mandatory prompt cost must be nonnegative")
    return value


def _evidence(supplied: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[int, ...]]:
    evidence_ids = _ids(supplied)
    evidence_costs = _costs(supplied)
    if len(evidence_ids) != len(evidence_costs):
        raise ContractViolation("INVALID_PARAMETER", "evidence ids and costs must align")
    if len(evidence_ids) > _MAX_ITEMS:
        raise ContractViolation("INVALID_PARAMETER", "item count exceeds the declared bound")
    if len(set(evidence_ids)) != len(evidence_ids):
        raise ContractViolation("INVALID_PARAMETER", "duplicate evidence id")
    return evidence_ids, evidence_costs


def _ids(supplied: Mapping[str, Any]) -> tuple[str, ...]:
    value = _required_sequence(supplied, "evidence_ids", "evidence ids require a list")
    items: list[str] = []
    for item in value:
        if type(item) is not str:
            raise ContractViolation("INVALID_PARAMETER", "evidence id requires a string")
        if item == "":
            raise ContractViolation("INVALID_PARAMETER", "evidence id must be nonempty")
        if len(item) > _MAX_ID:
            raise ContractViolation("INVALID_PARAMETER", "evidence id exceeds the declared bound")
        items.append(item)
    return tuple(items)


def _costs(supplied: Mapping[str, Any]) -> tuple[int, ...]:
    value = _required_sequence(supplied, "evidence_costs", "evidence costs require a list")
    items: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "item cost requires an int")
        if item < 1:
            raise ContractViolation("INVALID_PARAMETER", "item cost must be positive")
        if item > _MAX_ITEM:
            raise ContractViolation("INVALID_PARAMETER", "item cost exceeds the declared bound")
        items.append(item)
    return tuple(items)


def _required_sequence(
    supplied: Mapping[str, Any],
    key: str,
    message: str,
) -> list[Any] | tuple[Any, ...]:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", message)
    return value


def _required_int(supplied: Mapping[str, Any], key: str) -> int:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    return value


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == PREFIX_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged prefix packing descriptor is missing")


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
    packed: PackedPrefix,
    prompt_limit: int,
    used: int,
    evidence_cost: int,
    unused: int,
    generation_reserve: int,
) -> tuple[OutputValue, ...]:
    return (
        _id_table("selected", packed.selected_ids),
        _id_table("omitted", packed.omitted_ids),
        _overflow_table(packed.first_overflow_id),
        _count("prompt_limit", prompt_limit),
        _count("used_prompt_cost", used),
        _count("evidence_cost", evidence_cost),
        _count("unused_prompt_capacity", unused),
        _count("generation_reserve", generation_reserve),
    )


def _id_table(output_id: str, evidence_ids: tuple[str, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="unavailable", reason_code=evidence_id, unit="id"),
        )
        for index, evidence_id in enumerate(evidence_ids)
    )
    return _table(output_id, ("position", "evidence_id"), ("int", "tagged_scalar"), rows)


def _overflow_table(evidence_id: str | None) -> OutputValue:
    if evidence_id is None:
        rows: tuple[tuple[ScalarValue, ...], ...] = ()
    else:
        rows = ((ScalarValue(state="unavailable", reason_code=evidence_id, unit="id"),),)
    return _table("first_overflow", ("evidence_id",), ("tagged_scalar",), rows)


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
