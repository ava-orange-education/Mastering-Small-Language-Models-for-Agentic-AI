"""Versioned strict JSON for contract data. Not RFC 8785."""

import json
import math
from typing import Any

from utm_lab.contracts.units import SCHEMA_VERSION


def assert_schema_version(version: str) -> None:
    parts = version.split(".")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise ValueError("contract schema version is invalid")
    if parts[0] != SCHEMA_VERSION.split(".", maxsplit=1)[0]:
        raise ValueError("major schema mismatch")


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def parse_strict_json(text: str) -> Any:
    def reject_constant(token: str) -> None:
        raise ValueError(f"nonfinite JSON token: {token}")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        parsed: dict[str, Any] = {}
        for key, item in items:
            if key in parsed:
                raise ValueError(f"duplicate object key: {key}")
            parsed[key] = item
        return parsed

    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=pairs)


def canonicalize_signed_zero(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("nonfinite scientific parameter")
    if value == 0.0:
        return 0.0
    return value
