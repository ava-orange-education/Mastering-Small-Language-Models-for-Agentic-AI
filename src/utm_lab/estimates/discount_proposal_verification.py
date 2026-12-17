"""Discount calculation and proposal verification.

C09-A03, pp. 215-218, and Code 9.1.py, p. 216, are the public references.
Integer cents, basis points, and one final-price half-up rounding are
supplementary policies. Arithmetic stays in exact integers.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import DISCOUNT_EXPERIMENT_ID, DISCOUNT_PARAMETER_KEYS

_BASIS = 10_000
_HALF = 5_000
_MAX_BASE = 15_000
_MAX_PROPOSED = 25_000
_MAX_NUMERATOR = 127_500_000
_MAX_SIGNED = 15_000
_MAX_SERIAL = 40_000
_RECORDED_ASSUMPTIONS = (
    "C09-A03 is pages 215-218. Code 9.1.py is page 216.",
    "Integer cents, basis points, and final-price half-up rounding are supplementary policies.",
    "expected_final_cents = (base_cents * (10000-discount_bps) + 5000) // 10000.",
    "signed_difference = proposed_final_cents - expected_final_cents. matches is exact equality.",
    "A well-formed incorrect proposal remains a successful diagnostic.",
    (
        "Bounds: base 15000; proposed 25000; discount 0 to 10000; "
        "numerator base*(10000-discount) at most 127500000; "
        "absolute signed difference at most 15000; "
        "serialized base+proposed+discount at most 40000."
    ),
)


class DiscountProposalResult(BaseModel):
    """Expected final cents, signed proposal difference, and exact match."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_cents: StrictInt
    discount_bps: StrictInt
    proposed_final_cents: StrictInt
    numerator: StrictInt
    expected_final_cents: StrictInt
    signed_difference: StrictInt
    matches: StrictBool
    outputs: tuple[OutputValue, ...]


def resolve_discount_proposal(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate amounts and arithmetic bounds before the handler calculates."""
    unknown = set(supplied) - set(DISCOUNT_PARAMETER_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    base = _amount(supplied, "base_cents", _MAX_BASE, "base amount exceeds the declared bound")
    discount = _discount(supplied)
    proposed = _amount(
        supplied,
        "proposed_final_cents",
        _MAX_PROPOSED,
        "proposed amount exceeds the declared bound",
    )
    numerator, _expected, difference = _arithmetic(base, discount, proposed)
    if numerator > _MAX_NUMERATOR:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "intermediate arithmetic exceeds the declared bound",
        )
    if difference > _MAX_SIGNED or difference < -_MAX_SIGNED:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "signed difference exceeds the declared bound",
        )
    if base + proposed + discount > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized discount output exceeds the declared bound",
        )
    return _checked(
        experiment,
        {
            "base_cents": base,
            "discount_bps": discount,
            "proposed_final_cents": proposed,
        },
    )


def estimate_discount_proposal(raw: Mapping[str, Any] | None = None) -> DiscountProposalResult:
    """Validate one proposal, then apply the fixed half-up price once."""
    experiment = _descriptor()
    resolved = resolve_discount_proposal(experiment, {} if raw is None else raw)
    base = resolved["base_cents"]
    discount = resolved["discount_bps"]
    proposed = resolved["proposed_final_cents"]
    numerator, expected, difference = _arithmetic(base, discount, proposed)
    return DiscountProposalResult(
        base_cents=base,
        discount_bps=discount,
        proposed_final_cents=proposed,
        numerator=numerator,
        expected_final_cents=expected,
        signed_difference=difference,
        matches=difference == 0,
        outputs=_outputs(expected, difference),
    )


def _arithmetic(base: int, discount: int, proposed: int) -> tuple[int, int, int]:
    numerator = base * (_BASIS - discount)
    expected = (numerator + _HALF) // _BASIS
    return numerator, expected, proposed - expected


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == DISCOUNT_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged discount proposal descriptor is missing")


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


def _discount(supplied: Mapping[str, Any]) -> int:
    value = _required_int(supplied, "discount_bps")
    if value < 0 or value > _BASIS:
        raise ContractViolation("INVALID_PARAMETER", "discount is outside the declared range")
    return value


def _amount(supplied: Mapping[str, Any], key: str, cap: int, over_message: str) -> int:
    value = _required_int(supplied, key)
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a negative value")
    if value > cap:
        raise ContractViolation("INVALID_PARAMETER", over_message)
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


def _outputs(expected: int, difference: int) -> tuple[OutputValue, ...]:
    return (
        _count("expected_final_cents", expected),
        _count("signed_difference", difference),
        _count("matches", 1 if difference == 0 else 0),
    )


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
