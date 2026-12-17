"""E03 parameter specifications and one-pass resolution."""

import math
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr, model_validator

from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.serialize import canonicalize_signed_zero
from utm_lab.contracts.text import assert_public_text

ParameterType = Literal[
    "bool",
    "int",
    "float",
    "enum",
    "string",
    "string_list",
    "numeric_list",
    "bool_list",
    "numeric_matrix",
    "string_matrix",
]
ModeName = Literal["A", "B", "C"]
ResolvedValue = bool | int | float | str | tuple[Any, ...]


class ParameterSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: StrictStr
    type: ParameterType
    has_default: StrictBool
    default: Any = None
    required: StrictBool = True
    nullable: StrictBool = False
    allowed_values: tuple[str, ...] = ()
    minimum: int | float | None = None
    maximum: int | float | None = None
    minimum_inclusive: StrictBool = True
    maximum_inclusive: StrictBool = True
    step: int | float | None = None
    step_is_domain_constraint: StrictBool = False
    units: StrictStr | None = None
    description: StrictStr = ""
    max_length: int | None = None
    max_rows: int | None = None
    max_cols: int | None = None
    active: StrictBool = True
    applicable_modes: tuple[ModeName, ...] | None = None
    validation_rule_ids: tuple[str, ...] = ()
    display_group: StrictStr | None = None
    signed_zero_irrelevant: StrictBool = False

    @model_validator(mode="after")
    def spec_is_bounded(self) -> "ParameterSpec":
        assert_public_text(self.description, "description")
        if self.units is not None:
            assert_public_text(self.units, "units")
        if self.type == "enum" and not self.allowed_values:
            raise ValueError("enum parameters require allowed values")
        if self.type in {"string", "string_list", "numeric_list", "bool_list"} and (
            self.max_length is None or self.max_length < 1
        ):
            raise ValueError("string and list parameters require a positive max_length")
        if self.type in {"numeric_matrix", "string_matrix"} and (
            self.max_rows is None
            or self.max_cols is None
            or self.max_rows < 1
            or self.max_cols < 1
        ):
            raise ValueError("matrix parameters require positive row and column bounds")
        if self.step_is_domain_constraint and self.step is None:
            raise ValueError("a domain step must be declared")
        if self.signed_zero_irrelevant and self.type != "float":
            raise ValueError("signed-zero canonicalization applies only to floats")
        if not self.has_default and self.default is not None:
            raise ValueError("a missing default cannot carry a value")
        if self.has_default:
            check_parameter_value(self, self.default)
        return self


def is_active(spec: ParameterSpec, mode: ModeName) -> bool:
    if not spec.active:
        return False
    if spec.applicable_modes is None:
        return True
    return mode in spec.applicable_modes


def check_parameter_value(spec: ParameterSpec, value: Any) -> ResolvedValue:
    if value is None:
        if spec.nullable:
            return None
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{spec.key} rejects explicit null",
        )
    checked = _check_type(spec, value)
    return checked


def _check_type(spec: ParameterSpec, value: Any) -> ResolvedValue:
    if spec.type == "bool":
        if type(value) is not bool:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} requires a bool")
        return value
    if spec.type == "int":
        if type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} requires an int")
        _check_bounds(spec, value)
        _check_step(spec, value)
        return value
    if spec.type == "float":
        if type(value) is not float:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} requires a float")
        if not math.isfinite(value):
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} rejects nonfinite values")
        if spec.signed_zero_irrelevant:
            value = canonicalize_signed_zero(value)
        _check_bounds(spec, value)
        return value
    if spec.type == "enum":
        if type(value) is not str or value not in spec.allowed_values:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} is not an allowed enum")
        return value
    if spec.type == "string":
        if type(value) is not str:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} requires a string")
        assert_public_text(value, spec.key)
        if spec.max_length is not None and len(value) > spec.max_length:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} exceeds its length bound")
        return value
    if spec.type == "string_list":
        return _check_string_list(spec, value)
    if spec.type == "numeric_list":
        return _check_list(spec, value)
    if spec.type == "bool_list":
        return _check_bool_list(spec, value)
    if spec.type == "string_matrix":
        return _check_string_matrix(spec, value)
    return _check_matrix(spec, value)


def _check_bounds(spec: ParameterSpec, value: float) -> None:
    if spec.minimum is not None:
        below = value < spec.minimum or (
            not spec.minimum_inclusive and value == spec.minimum
        )
        if below:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} is below its minimum")
    if spec.maximum is not None:
        above = value > spec.maximum or (
            not spec.maximum_inclusive and value == spec.maximum
        )
        if above:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} is above its maximum")


def _check_step(spec: ParameterSpec, value: float) -> None:
    if not spec.step_is_domain_constraint or spec.step is None:
        return
    origin = 0 if spec.minimum is None else spec.minimum
    quotient = (value - origin) / spec.step
    if abs(quotient - round(quotient)) > 1e-9:
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} violates its step")


def _check_string_list(spec: ParameterSpec, value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} requires a list")
    if spec.max_length is not None and len(value) > spec.max_length:
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} exceeds its length bound")
    items: list[str] = []
    for item in value:
        if type(item) is not str:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} must be strings")
        items.append(item)
    return tuple(items)


def _check_bool_list(spec: ParameterSpec, value: Any) -> tuple[bool, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} requires a list")
    if spec.max_length is not None and len(value) > spec.max_length:
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} exceeds its length bound")
    items: list[bool] = []
    for item in value:
        if type(item) is not bool:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} must be bools")
        items.append(item)
    return tuple(items)


def _check_list(spec: ParameterSpec, value: Any) -> tuple[int | float, ...]:
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} requires a list")
    if spec.max_length is not None and len(value) > spec.max_length:
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} exceeds its length bound")
    items: list[int | float] = []
    for item in value:
        if type(item) is bool or type(item) not in {int, float}:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} contains a non-number")
        if type(item) is float and not math.isfinite(item):
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} rejects nonfinite values")
        items.append(item)
    return tuple(items)


def _check_string_matrix(spec: ParameterSpec, value: Any) -> tuple[tuple[str, ...], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} requires a matrix")
    if spec.max_rows is not None and len(value) > spec.max_rows:
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} exceeds its row bound")
    rows: list[tuple[str, ...]] = []
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} must contain lists")
        if spec.max_cols is not None and len(row) > spec.max_cols:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} exceeds its column bound")
        items: list[str] = []
        for item in row:
            if type(item) is not str:
                raise ContractViolation("INVALID_PARAMETER", f"{spec.key} must be strings")
            items.append(item)
        rows.append(tuple(items))
    return tuple(rows)


def _check_matrix(spec: ParameterSpec, value: Any) -> tuple[tuple[int | float, ...], ...]:
    if not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} requires a matrix")
    if spec.max_rows is not None and len(value) > spec.max_rows:
        raise ContractViolation("INVALID_PARAMETER", f"{spec.key} exceeds its row bound")
    rows: list[tuple[int | float, ...]] = []
    width: int | None = None
    for row in value:
        if not isinstance(row, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} must be rectangular")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} rejects a ragged matrix")
        if spec.max_cols is not None and len(row) > spec.max_cols:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} exceeds its column bound")
        checked = _check_list(
            spec.model_copy(update={"type": "numeric_list", "max_length": spec.max_cols}),
            row,
        )
        rows.append(checked)
    return tuple(rows)


def resolve_parameters(
    specs: tuple[ParameterSpec, ...],
    raw: Mapping[str, Any],
    *,
    mode: ModeName,
    preset_values: Mapping[str, Any] | None = None,
    max_parameter_product: int | None = None,
    product_parameter_keys: tuple[str, ...] = (),
) -> dict[str, ResolvedValue]:
    """Apply each declared default at most once. Explicit values win over presets."""
    spec_by_key = _spec_map(specs)
    preset = {} if preset_values is None else dict(preset_values)
    _reject_unknown(spec_by_key, raw, "raw parameter")
    _reject_unknown(spec_by_key, preset, "preset parameter")
    resolved: dict[str, ResolvedValue] = {}
    for spec in specs:
        active = is_active(spec, mode)
        in_raw = spec.key in raw
        in_preset = spec.key in preset
        if not active:
            if in_raw or in_preset:
                raise ContractViolation(
                    "INVALID_PARAMETER",
                    f"{spec.key} is inactive for mode {mode}",
                )
            continue
        if in_raw:
            resolved[spec.key] = check_parameter_value(spec, raw[spec.key])
        elif in_preset:
            resolved[spec.key] = check_parameter_value(spec, preset[spec.key])
        elif spec.has_default:
            resolved[spec.key] = check_parameter_value(spec, spec.default)
        elif spec.required:
            raise ContractViolation("INVALID_PARAMETER", f"{spec.key} is required")
    _enforce_product(resolved, product_parameter_keys, max_parameter_product)
    return resolved


def validate_resolved_parameters(
    specs: tuple[ParameterSpec, ...],
    values: Mapping[str, Any],
    *,
    mode: ModeName,
    max_parameter_product: int | None = None,
    product_parameter_keys: tuple[str, ...] = (),
) -> dict[str, ResolvedValue]:
    """Re-validate a complete resolved mapping without applying defaults."""
    spec_by_key = _spec_map(specs)
    _reject_unknown(spec_by_key, values, "resolved parameter")
    checked: dict[str, ResolvedValue] = {}
    for spec in specs:
        if not is_active(spec, mode):
            if spec.key in values:
                raise ContractViolation(
                    "INVALID_PARAMETER",
                    f"{spec.key} is inactive for mode {mode}",
                )
            continue
        if spec.key not in values:
            if spec.required:
                raise ContractViolation(
                    "INVALID_PARAMETER",
                    f"resolved inputs are missing {spec.key}",
                )
            continue
        checked[spec.key] = check_parameter_value(spec, values[spec.key])
    _enforce_product(checked, product_parameter_keys, max_parameter_product)
    return checked


def _spec_map(specs: tuple[ParameterSpec, ...]) -> dict[str, ParameterSpec]:
    spec_by_key: dict[str, ParameterSpec] = {}
    for spec in specs:
        if spec.key in spec_by_key:
            raise ContractViolation("INVALID_PARAMETER", f"duplicate parameter {spec.key}")
        spec_by_key[spec.key] = spec
    return spec_by_key


def _reject_unknown(
    spec_by_key: Mapping[str, ParameterSpec],
    values: Mapping[str, Any],
    label: str,
) -> None:
    unknown = [key for key in values if key not in spec_by_key]
    if unknown:
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"unknown {label}: {', '.join(sorted(unknown))}",
        )


def _enforce_product(
    values: Mapping[str, ResolvedValue],
    keys: tuple[str, ...],
    cap: int | None,
) -> None:
    if cap is None or not keys:
        return
    if any(key not in values for key in keys):
        return
    product = 1
    for key in keys:
        value = values[key]
        if type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} must be an int in the product")
        product *= value
        if product > cap:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "parameter product exceeds the declared cap",
            )
