"""Canonical SHA-256 fingerprint of six synthetic component digests.

C13-M01, p. 305, is the public reference. Canonical JSON encoding and the
synthetic digest inputs are supplementary.
"""

import hashlib
import json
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
from utm_lab.contracts.units import MANIFEST_EXPERIMENT_ID

_SCHEMA_VERSION = 1
_DIGEST_LENGTH = 64
_COMPONENT_COUNT = 6
_HEX = frozenset("0123456789abcdef")
_DIGEST_KEYS = (
    "weights",
    "tokenizer",
    "dataset_lineage",
    "configuration",
    "evaluation_report",
    "serving_specification",
)
_COUNT_KEY = "component_count"


class ReleaseManifestFingerprint(BaseModel):
    """Schema version, canonical byte count, and lowercase fingerprint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weights: StrictStr
    tokenizer: StrictStr
    dataset_lineage: StrictStr
    configuration: StrictStr
    evaluation_report: StrictStr
    serving_specification: StrictStr
    component_count: StrictInt
    schema_version: StrictInt
    byte_count: StrictInt
    fingerprint: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_release_manifest(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the six digests before a lease or a hash."""
    unknown = set(supplied) - set(_DIGEST_KEYS) - {_COUNT_KEY}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    components = {key: _digest(supplied, key) for key in _DIGEST_KEYS}
    _count(supplied)
    return _checked(experiment, {**components, _COUNT_KEY: _COMPONENT_COUNT})


def estimate_release_manifest(
    raw: Mapping[str, Any] | None = None,
) -> ReleaseManifestFingerprint:
    """Resolve one manifest, then fingerprint its canonical JSON payload."""
    experiment = _descriptor()
    resolved = resolve_release_manifest(experiment, {} if raw is None else raw)
    schema_version, byte_count, fingerprint = evaluate_release_manifest(resolved)
    return ReleaseManifestFingerprint(
        weights=resolved["weights"],
        tokenizer=resolved["tokenizer"],
        dataset_lineage=resolved["dataset_lineage"],
        configuration=resolved["configuration"],
        evaluation_report=resolved["evaluation_report"],
        serving_specification=resolved["serving_specification"],
        component_count=resolved["component_count"],
        schema_version=schema_version,
        byte_count=byte_count,
        fingerprint=fingerprint,
        outputs=_outputs(schema_version, byte_count),
    )


def evaluate_release_manifest(components: Mapping[str, str]) -> tuple[int, int, str]:
    """Hash the sorted compact JSON payload and return version, bytes, and digest."""
    payload = canonical_manifest_bytes(components)
    return _SCHEMA_VERSION, len(payload), hashlib.sha256(payload).hexdigest()


def canonical_manifest_bytes(components: Mapping[str, str]) -> bytes:
    """Encode schema version 1 and the six digests with sorted compact JSON."""
    body = {
        "schema_version": _SCHEMA_VERSION,
        "components": {key: components[key] for key in _DIGEST_KEYS},
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(supplied: Mapping[str, Any], key: str) -> str:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a string")
    if len(value) != _DIGEST_LENGTH or any(character not in _HEX for character in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{key} must be 64 lowercase hexadecimal characters",
        )
    return value


def _count(supplied: Mapping[str, Any]) -> None:
    if _COUNT_KEY not in supplied:
        return
    value = supplied[_COUNT_KEY]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "component_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "component_count requires an int")
    if value != _COMPONENT_COUNT:
        raise ContractViolation("INVALID_PARAMETER", "component_count is outside the declared range")


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == MANIFEST_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged release manifest descriptor is missing")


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


def _outputs(schema_version: int, byte_count: int) -> tuple[OutputValue, ...]:
    return (
        _count_output("schema_version", schema_version),
        _count_output("byte_count", byte_count),
    )


def _count_output(output_id: str, value: int) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="count"),
    )
