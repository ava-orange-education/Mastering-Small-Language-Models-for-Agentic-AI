"""Reader presets and draft checks. This module does not execute a run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from utm_lab.contracts.descriptors import ExperimentDescriptor, ParameterSpec
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.requests import build_resolved_request
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.serialize import canonical_json, parse_strict_json

_SCALAR_TYPES = {"bool", "int", "float", "enum", "string"}
_PRESETS = Path(__file__).with_name("data") / "reader_presets.json"


def load_reader_presets() -> dict[str, list[dict[str, Any]]]:
    payload = json.loads(_PRESETS.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("reader presets must be an object")
    return payload


def presets_for(experiment_id: str) -> list[dict[str, Any]]:
    presets = load_reader_presets().get(experiment_id) or []
    if not presets:
        raise ValueError(f"{experiment_id} has no reader preset")
    return presets


def is_structured(spec: ParameterSpec) -> bool:
    return spec.type not in _SCALAR_TYPES


def resolved_preset(experiment: ExperimentDescriptor, values: dict[str, Any]) -> dict[str, Any]:
    """Resolve a preset into editable parameters. Resolution does not acquire a lease."""
    resolved = build_resolved_request(
        experiment,
        values,
        run_id="preset",
        action_id="preset-resolution",
        mode="A",
    )
    return _json_ready(resolved.parameters)


def widget_value(spec: ParameterSpec, value: Any) -> Any:
    if is_structured(spec):
        return json.dumps(_json_ready(value), indent=2, ensure_ascii=False)
    if spec.type == "int":
        return int(value)
    if spec.type == "float":
        return float(value)
    if spec.type == "bool":
        return bool(value)
    return str(value)


def draft_from_widgets(
    experiment: ExperimentDescriptor,
    widgets: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    draft: dict[str, Any] = {}
    for spec in experiment.parameter_specs:
        if spec.key not in widgets:
            continue
        raw = widgets[spec.key]
        if is_structured(spec):
            if not isinstance(raw, str):
                return None, f"INVALID_PARAMETER: {spec.key} must be structured text"
            try:
                draft[spec.key] = parse_strict_json(raw)
            except ValueError as exc:
                return None, f"INVALID_PARAMETER: {spec.key} is not valid JSON ({exc})"
        else:
            draft[spec.key] = raw
    message = validation_message(experiment, draft)
    if message is not None:
        return None, message
    return draft, None


def validation_message(experiment: ExperimentDescriptor, draft: dict[str, Any]) -> str | None:
    try:
        build_resolved_request(
            experiment,
            draft,
            run_id="draft",
            action_id="draft-validation",
            mode="A",
        )
    except ContractViolation as exc:
        return f"{exc.code}: {exc.message}"
    except ValueError as exc:
        return f"INVALID_PARAMETER: {exc}"
    return None


def action_id_for_draft(experiment_id: str, draft: dict[str, Any]) -> str:
    body = {"experiment_id": experiment_id, "parameters": _json_ready(draft)}
    digest = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    return f"lab-{digest[:32]}"


def format_scalar(scalar: ScalarValue) -> str:
    if scalar.state == "finite":
        if scalar.value == 0:
            return "0 (finite)"
        return str(scalar.value)
    if scalar.state == "unavailable":
        return f"unavailable: {scalar.reason_code}"
    if scalar.state == "positive_infinity":
        return "positive_infinity"
    if scalar.state == "negative_infinity":
        return "negative_infinity"
    return f"{scalar.state}: {scalar.reason_code}"


def format_cell(scalar: ScalarValue) -> str:
    return format_scalar(scalar)


def _json_ready(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    return value
