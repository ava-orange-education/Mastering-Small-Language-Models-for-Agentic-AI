"""Draft validation and committed-result display helpers. No UI framework imports."""

import hashlib

from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.serialize import canonical_json
from utm_lab.contracts.units import CHAPTER1_PARAMETER_KEYS
from utm_lab.execution.coordinator import RunSnapshot

_OTHER_FACTORS = (
    "batch",
    "layers",
    "kv_heads",
    "head_dim",
    "bytes_per_element",
)


def draft_from_descriptor(experiment: ExperimentDescriptor) -> dict[str, int]:
    return {spec.key: int(spec.default) for spec in experiment.parameter_specs}


def action_id_for(draft: dict[str, int]) -> str:
    body = {key: int(draft[key]) for key in CHAPTER1_PARAMETER_KEYS}
    digest = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    return f"ch01-{digest[:32]}"


def validation_message(experiment: ExperimentDescriptor, draft: dict[str, int]) -> str | None:
    try:
        resolved = resolve_parameters(
            experiment.parameter_specs,
            draft,
            mode="A",
            max_parameter_product=experiment.limits.max_parameter_product,
            product_parameter_keys=experiment.limits.product_parameter_keys,
        )
        validate_resolved_parameters(
            experiment.parameter_specs,
            resolved,
            mode="A",
            max_parameter_product=experiment.limits.max_parameter_product,
            product_parameter_keys=experiment.limits.product_parameter_keys,
        )
    except ContractViolation as exc:
        return f"{exc.code}: {exc.message}"
    return None


def scalar_value(snapshot: RunSnapshot, output_id: str) -> int | float:
    if snapshot.result is None:
        raise ValueError("committed result is missing")
    for output in snapshot.result.outputs:
        if output.output_id == output_id and output.scalar is not None and output.scalar.value is not None:
            return output.scalar.value
    raise ValueError(f"committed output {output_id} is missing")


def comparison_points(snapshots: tuple[RunSnapshot, ...]) -> tuple[tuple[int, float], ...]:
    """Return committed token and MiB points when five factors match. Do not invent points."""
    grouped: dict[tuple[int, ...], list[tuple[int, float]]] = {}
    for snapshot in snapshots:
        if snapshot.state != "succeeded" or snapshot.resolved_request is None or snapshot.result is None:
            continue
        parameters = snapshot.resolved_request.parameters
        signature = tuple(int(parameters[key]) for key in _OTHER_FACTORS)
        point = (int(parameters["cached_tokens"]), float(scalar_value(snapshot, "kv_cache_mib")))
        grouped.setdefault(signature, []).append(point)
    for points in grouped.values():
        if len({token for token, _mib in points}) >= 2:
            ordered = sorted(set(points))
            return tuple(ordered)
    return ()
