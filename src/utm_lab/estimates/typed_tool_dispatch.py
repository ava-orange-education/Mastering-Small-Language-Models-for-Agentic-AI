"""Typed tool dispatch against one fixed registry and host policy.

C10-M01 p. 229, C10-M02 and C10-A02 pp. 230-233, Code 10.1.py p. 232, and
Code 10.8.pseudo p. 246 are the public references. Strict argument validation
and the diagnostic outcome codes are supplementary. add_numbers is permitted.
send_email is registered and denied. Arithmetic stays in exact integers.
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
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.text import assert_public_text
from utm_lab.contracts.units import DISPATCH_EXPERIMENT_ID

_ADD = "add_numbers"
_EMAIL = "send_email"
_UNKNOWN = "unknown_tool"
_INVALID = "invalid_arguments"
_DENIED = "policy_denied"
_VERIFIED = "verified"
_NOT_REACHED = "not_reached"
_VALIDATION_INVALID = "invalid"
_VALID = "valid"
_AUTH_DENIED = "denied"
_ADMITTED = "admitted"
_INT = "int"
_BOOL = "bool"
_STR = "str"
_TAGS = (_INT, _BOOL, _STR)
_MAX_NAME = 16
_MAX_KEYS = 4
_MAX_KEY = 16
_MAX_ABS = 1000
_MAX_STRING = 40
_MAX_WORK = 24
_MAX_SERIAL = 32
_SCHEMA = {
    _ADD: (_INT, ("a", "b")),
    _EMAIL: (_STR, ("to", "subject", "body")),
}
_PERMITTED = frozenset({_ADD})
_OUTCOME_CODES = {_UNKNOWN: 1, _INVALID: 2, _DENIED: 3, _VERIFIED: 4}
_TOOL_CODES = {_UNKNOWN: 0, _ADD: 1, _EMAIL: 2}
_VALIDATION_CODES = {_NOT_REACHED: 0, _VALIDATION_INVALID: 1, _VALID: 2}
_AUTHORIZATION_CODES = {_NOT_REACHED: 0, _AUTH_DENIED: 1, _ADMITTED: 2}
_SUPPLIED_KEYS = (
    "tool_name",
    "arguments",
    "argument_keys",
    "argument_tags",
    "argument_literals",
    "argument_count",
)
_RECORDED_ASSUMPTIONS = (
    "C10-M01 is page 229. C10-M02 and C10-A02, Chapter 10 section 2, are pages 230-233.",
    "Code 10.1.py is page 232. Code 10.8.pseudo is page 246.",
    "Strict argument validation and diagnostic outcome codes are supplementary.",
    "The registry is add_numbers and send_email. The host permits add_numbers and denies send_email.",
    "Order is resolve, validate, authorize, bind, then one dispatch. There is no retry.",
    "Outcome codes are 1 unknown_tool, 2 invalid_arguments, 3 policy_denied, 4 verified.",
    (
        "Bounds: tool name 16; keys 4; key length 16; absolute integer 1000; "
        "string 40; work name+3*keys at most 24; serialized 2*name+keys at most 32."
    ),
)


class TypedToolDispatchResult(BaseModel):
    """One envelope, the stage evidence, and an observation only after verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_name: StrictStr
    argument_keys: tuple[str, ...]
    argument_tags: tuple[str, ...]
    argument_literals: tuple[str, ...]
    outcome: StrictStr
    validation_state: StrictStr
    authorization_state: StrictStr
    dispatch_count: StrictInt
    observation: StrictInt | None = None
    dispatched_arguments: tuple[tuple[str, int], ...] = ()
    mock_invocations: StrictInt
    outputs: tuple[OutputValue, ...]


def resolve_typed_tool_dispatch(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the envelope before any tool schema or host decision."""
    unknown = set(supplied) - set(_SUPPLIED_KEYS)
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    name = _tool_name(supplied)
    keys, tags, literals = _arguments(supplied)
    _declared_count(supplied, len(keys))
    _resource_bounds(len(name), len(keys))
    return _checked(
        experiment,
        {
            "tool_name": name,
            "argument_keys": keys,
            "argument_tags": tags,
            "argument_literals": literals,
            "argument_count": len(keys),
        },
    )


def estimate_typed_tool_dispatch(
    raw: Mapping[str, Any] | None = None,
) -> TypedToolDispatchResult:
    """Validate one envelope, then resolve, check, authorize, and maybe dispatch."""
    experiment = _descriptor()
    resolved = resolve_typed_tool_dispatch(experiment, {} if raw is None else raw)
    return _dispatch(resolved)


def execute_tool(tool_name: str, arguments: tuple[tuple[str, int], ...]) -> int:
    """Run the admitted in-memory tool on its canonical argument snapshot."""
    values = dict(arguments)
    if tool_name == _ADD:
        return values["a"] + values["b"]
    if tool_name == _EMAIL:
        return 1
    raise LookupError("unregistered tool dispatched")


def _dispatch(resolved: Mapping[str, Any]) -> TypedToolDispatchResult:
    name = resolved["tool_name"]
    keys = tuple(resolved["argument_keys"])
    tags = tuple(resolved["argument_tags"])
    literals = tuple(resolved["argument_literals"])
    values = tuple(
        (key, _restore(tag, literal))
        for key, tag, literal in zip(keys, tags, literals, strict=True)
    )
    binding = _SCHEMA.get(name)
    if binding is None:
        return _result(resolved, _UNKNOWN, _NOT_REACHED, _NOT_REACHED, 0, None, ())
    kind, required = binding
    if not _arguments_match(values, kind, required):
        return _result(resolved, _INVALID, _VALIDATION_INVALID, _NOT_REACHED, 0, None, ())
    if name not in _PERMITTED:
        return _result(resolved, _DENIED, _VALID, _AUTH_DENIED, 0, None, ())
    snapshot = tuple((key, value) for key, value in values)
    observed = execute_tool(name, snapshot)
    expected = _expected_observation(name, snapshot)
    if observed != expected:
        raise ContractViolation("OUTPUT_CONTRACT", "the tool observation failed verification")
    return _result(resolved, _VERIFIED, _VALID, _ADMITTED, 1, observed, snapshot)


def _arguments_match(
    values: tuple[tuple[str, int | bool | str], ...],
    kind: str,
    required: tuple[str, ...],
) -> bool:
    keys = tuple(key for key, _value in values)
    if len(keys) != len(required) or set(keys) != set(required):
        return False
    for _key, value in values:
        if kind == _INT and type(value) is not int:
            return False
        if kind == _STR and (type(value) is not str or value == ""):
            return False
    return True


def _expected_observation(tool_name: str, snapshot: tuple[tuple[str, int], ...]) -> int:
    if tool_name != _ADD:
        raise ContractViolation("OUTPUT_CONTRACT", "the host admitted an unpermitted tool")
    values = dict(snapshot)
    return values["a"] + values["b"]


def _result(
    resolved: Mapping[str, Any],
    outcome: str,
    validation_state: str,
    authorization_state: str,
    dispatch_count: int,
    observation: int | None,
    snapshot: tuple[tuple[str, int], ...],
) -> TypedToolDispatchResult:
    return TypedToolDispatchResult(
        tool_name=resolved["tool_name"],
        argument_keys=tuple(resolved["argument_keys"]),
        argument_tags=tuple(resolved["argument_tags"]),
        argument_literals=tuple(resolved["argument_literals"]),
        outcome=outcome,
        validation_state=validation_state,
        authorization_state=authorization_state,
        dispatch_count=dispatch_count,
        observation=observation,
        dispatched_arguments=snapshot,
        mock_invocations=dispatch_count,
        outputs=_outputs(
            resolved["tool_name"],
            outcome,
            validation_state,
            authorization_state,
            dispatch_count,
            observation,
        ),
    )


def _resource_bounds(name_length: int, key_count: int) -> None:
    if name_length + 3 * key_count > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "tool work exceeds the declared bound")
    if 2 * name_length + key_count > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized tool output exceeds the declared bound",
        )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == DISPATCH_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged typed tool descriptor is missing")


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


def _tool_name(supplied: Mapping[str, Any]) -> str:
    if "tool_name" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "tool_name is required")
    value = supplied["tool_name"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "tool_name rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "tool_name requires a string")
    if value == "":
        raise ContractViolation("INVALID_PARAMETER", "tool name must be nonempty")
    if len(value) > _MAX_NAME:
        raise ContractViolation("INVALID_PARAMETER", "tool name exceeds the declared bound")
    _public(value, "tool name rejects private paths")
    return value


def _arguments(supplied: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if "arguments" in supplied:
        keys, tags, literals = _object_arguments(supplied["arguments"])
        _columns_agree(supplied, keys, tags, literals)
        return keys, tags, literals
    return _column_arguments(supplied)


def _object_arguments(
    value: Any,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "arguments rejects explicit null")
    if isinstance(value, (str, bytes, list, tuple)) or not isinstance(value, Mapping):
        raise ContractViolation("INVALID_PARAMETER", "arguments requires an object")
    if len(value) > _MAX_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "argument count exceeds the declared bound")
    keys: list[str] = []
    tags: list[str] = []
    literals: list[str] = []
    for key, item in value.items():
        keys.append(_key(key))
        tag, literal = _envelope_value(item)
        tags.append(tag)
        literals.append(literal)
    return tuple(keys), tuple(tags), tuple(literals)


def _column_arguments(
    supplied: Mapping[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    keys = _text_row(supplied, "argument_keys")
    tags = _text_row(supplied, "argument_tags")
    literals = _text_row(supplied, "argument_literals")
    if not (len(keys) == len(tags) == len(literals)):
        raise ContractViolation("INVALID_PARAMETER", "argument columns do not align")
    if len(keys) > _MAX_KEYS:
        raise ContractViolation("INVALID_PARAMETER", "argument count exceeds the declared bound")
    checked_keys = tuple(_key(key) for key in keys)
    checked_tags: list[str] = []
    checked_literals: list[str] = []
    for tag, literal in zip(tags, literals, strict=True):
        if tag not in _TAGS:
            raise ContractViolation("INVALID_PARAMETER", "argument tag is not allowed")
        checked_tags.append(tag)
        checked_literals.append(_literal(tag, literal))
    return checked_keys, tuple(checked_tags), tuple(checked_literals)


def _columns_agree(
    supplied: Mapping[str, Any],
    keys: tuple[str, ...],
    tags: tuple[str, ...],
    literals: tuple[str, ...],
) -> None:
    present = [key for key in ("argument_keys", "argument_tags", "argument_literals") if key in supplied]
    if not present:
        return
    if present != ["argument_keys", "argument_tags", "argument_literals"]:
        raise ContractViolation("INVALID_PARAMETER", "argument columns do not align")
    columns = _column_arguments(supplied)
    if columns != (keys, tags, literals):
        raise ContractViolation("INVALID_PARAMETER", "arguments do not match the canonical snapshot")


def _text_row(supplied: Mapping[str, Any], key: str) -> tuple[str, ...]:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a list")
    items: list[str] = []
    for item in value:
        if type(item) is not str:
            raise ContractViolation("INVALID_PARAMETER", f"{key} must be strings")
        items.append(item)
    return tuple(items)


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if "argument_count" not in supplied:
        return
    value = supplied["argument_count"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "argument_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "argument_count requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", "argument_count does not match the arguments")


def _key(value: Any) -> str:
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "argument keys must be strings")
    if value == "":
        raise ContractViolation("INVALID_PARAMETER", "argument key must be nonempty")
    if len(value) > _MAX_KEY:
        raise ContractViolation("INVALID_PARAMETER", "argument key exceeds the declared bound")
    _public(value, "argument key rejects private paths")
    return value


def _envelope_value(value: Any) -> tuple[str, str]:
    if type(value) is bool:
        return _BOOL, "true" if value else "false"
    if type(value) is int:
        if value > _MAX_ABS or value < -_MAX_ABS:
            raise ContractViolation(
                "INVALID_PARAMETER",
                "argument magnitude exceeds the declared bound",
            )
        return _INT, str(value)
    if type(value) is str:
        return _STR, _string(value)
    raise ContractViolation(
        "INVALID_PARAMETER",
        "argument values must be an int, bool, or string",
    )


def _literal(tag: str, value: str) -> str:
    if tag == _BOOL:
        if value not in {"true", "false"}:
            raise ContractViolation("INVALID_PARAMETER", "argument literal is not a strict bool")
        return value
    if tag == _INT:
        return _int_literal(value)
    return _string(value)


def _int_literal(value: str) -> str:
    if len(value) > len(str(_MAX_ABS)) + 1:
        raise ContractViolation("INVALID_PARAMETER", "argument magnitude exceeds the declared bound")
    if value in {"", "-", "+"} or value.startswith("+") or not _canonical_int(value):
        raise ContractViolation("INVALID_PARAMETER", "argument literal is not a strict integer")
    number = int(value)
    if number > _MAX_ABS or number < -_MAX_ABS:
        raise ContractViolation("INVALID_PARAMETER", "argument magnitude exceeds the declared bound")
    return str(number)


def _canonical_int(value: str) -> bool:
    digits = value.removeprefix("-")
    if digits == "0":
        return True
    return digits.isdigit() and not digits.startswith("0")


def _string(value: str) -> str:
    if len(value) > _MAX_STRING:
        raise ContractViolation("INVALID_PARAMETER", "argument string exceeds the declared bound")
    _public(value, "argument string rejects private paths")
    return value


def _restore(tag: str, literal: str) -> int | bool | str:
    if tag == _INT:
        return int(literal)
    if tag == _BOOL:
        return literal == "true"
    return literal


def _public(value: str, message: str) -> None:
    try:
        assert_public_text(value, "argument")
    except ValueError as caught:
        raise ContractViolation("INVALID_PARAMETER", message) from caught


def _outputs(
    tool_name: str,
    outcome: str,
    validation_state: str,
    authorization_state: str,
    dispatch_count: int,
    observation: int | None,
) -> tuple[OutputValue, ...]:
    outputs = [
        _count("tool_code", _TOOL_CODES.get(tool_name, 0)),
        _count("outcome", _OUTCOME_CODES[outcome]),
        _count("validation_state", _VALIDATION_CODES[validation_state]),
        _count("authorization_state", _AUTHORIZATION_CODES[authorization_state]),
        _count("dispatch_count", dispatch_count),
    ]
    if observation is not None:
        outputs.append(_count("observation", observation))
    return tuple(outputs)


def _count(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
