"""Expected additive loss over synthetic failure modes.

C15-M01, p. 352, is the public reference. Integer basis points and exact
accounting are supplementary. Each probability is a marginal, so the
probabilities may sum above one. Losses add when events co-occur.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import RISK_EXPERIMENT_ID

_MODES = "modes"
_COUNT = "mode_count"
_ROW_KEYS = ("mode_id", "probability_bps", "impact_units")
_MODE_MAX = 8
_ID_MAX = 16
_PROBABILITY_MAX = 10_000
_IMPACT_MAX = 1_000_000
_PRODUCT_MAX = 100_000
_SUM_MAX = 200_000
_SCALE = 10_000
_IDENTIFIER = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
)
_ROW_LIMIT = 8


class AdditiveRisk(BaseModel):
    """Ordered contributions, the exact numerator, and the expected loss."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode_ids: tuple[StrictStr, ...]
    numerators: tuple[StrictInt, ...]
    contributions: tuple[StrictFloat, ...]
    numerator: StrictInt
    expected_loss: StrictFloat
    evidence: StrictStr
    outputs: tuple[OutputValue, ...]


def resolve_expected_risk(
    experiment: ExperimentDescriptor,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every mode, product, and sum before a lease."""
    unknown = set(supplied) - {_MODES, _COUNT}
    if unknown:
        raise ContractViolation("INVALID_PARAMETER", "request contains an unknown parameter")
    modes = _modes(supplied.get(_MODES, _MISSING))
    _declared_count(supplied, len(modes))
    return _checked(
        experiment,
        {
            _MODES: [
                [mode_id, str(probability), str(impact)]
                for mode_id, probability, impact in modes
            ],
            _COUNT: len(modes),
        },
    )


def estimate_expected_risk(raw: Mapping[str, Any] | None = None) -> AdditiveRisk:
    """Resolve one supplied collection, then add its expected losses."""
    experiment = _descriptor()
    resolved = resolve_expected_risk(experiment, {} if raw is None else raw)
    return evaluate_expected_risk(resolved)


def evaluate_expected_risk(resolved: Mapping[str, Any]) -> AdditiveRisk:
    """Add losses for a collection that has already passed validation."""
    rows = tuple(
        (row[0], int(row[1]) * int(row[2]))
        for row in resolved[_MODES]
    )
    numerators = tuple(numerator for _mode_id, numerator in rows)
    total = sum(numerators)
    contributions = tuple(numerator / _SCALE for numerator in numerators)
    expected = total / _SCALE
    evidence = risk_evidence(
        tuple(mode_id for mode_id, _numerator in rows),
        contributions,
        total,
        expected,
    )
    return AdditiveRisk(
        mode_ids=tuple(mode_id for mode_id, _numerator in rows),
        numerators=numerators,
        contributions=contributions,
        numerator=total,
        expected_loss=expected,
        evidence=evidence,
        outputs=_outputs(contributions, total, expected),
    )


def risk_evidence(
    mode_ids: tuple[str, ...],
    contributions: tuple[float, ...],
    numerator: int,
    expected_loss: float,
) -> str:
    """Join the exact numerator, the total, and the ordered contributions."""
    body = ",".join(
        f"{mode_id}:{contribution}"
        for mode_id, contribution in zip(mode_ids, contributions, strict=True)
    )
    return f"{numerator}|{expected_loss}|{body}"


class _Missing:
    pass


_MISSING = _Missing()


def _modes(value: Any) -> tuple[tuple[str, int, int], ...]:
    if value is _MISSING:
        raise ContractViolation("INVALID_PARAMETER", "modes is required")
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "modes rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ContractViolation("INVALID_PARAMETER", "modes requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "modes requires a row")
    if len(value) > _MODE_MAX:
        raise ContractViolation("INVALID_PARAMETER", "modes exceeds its bound")
    parsed = tuple(_mode(item) for item in value)
    ids = [mode_id for mode_id, _probability, _impact in parsed]
    if len(ids) != len(set(ids)):
        raise ContractViolation("INVALID_PARAMETER", "duplicate mode id")
    numerators = tuple(probability * impact for _mode_id, probability, impact in parsed)
    if any(numerator > _PRODUCT_MAX for numerator in numerators):
        raise ContractViolation("INVALID_PARAMETER", "product exceeds its bound")
    if sum(numerators) > _SUM_MAX:
        raise ContractViolation("INVALID_PARAMETER", "sum exceeds its bound")
    return parsed


def _mode(value: Any) -> tuple[str, int, int]:
    if isinstance(value, Mapping):
        unknown = set(value) - set(_ROW_KEYS)
        if unknown:
            raise ContractViolation("INVALID_PARAMETER", "modes contains an unknown key")
        if any(key not in value for key in _ROW_KEYS):
            missing = next(key for key in _ROW_KEYS if key not in value)
            raise ContractViolation("INVALID_PARAMETER", f"modes.{missing} is required")
        mode_id = _identifier(value["mode_id"])
        probability = _integer(value["probability_bps"], "probability_bps", _PROBABILITY_MAX)
        impact = _integer(value["impact_units"], "impact_units", _IMPACT_MAX)
    elif isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ContractViolation("INVALID_PARAMETER", "modes rows require three fields")
    else:
        mode_id = _identifier(value[0])
        probability = _integer(value[1], "probability_bps", _PROBABILITY_MAX)
        impact = _integer(value[2], "impact_units", _IMPACT_MAX)
    return mode_id, probability, impact


def _integer(value: Any, name: str, high: int) -> int:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if type(value) is int:
        number = value
    elif type(value) is str and value.isdigit() and str(int(value)) == value:
        number = int(value)
    else:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires an int")
    if number < 0 or number > high:
        raise ContractViolation("INVALID_PARAMETER", f"{name} is outside the declared range")
    return number


def _identifier(value: Any) -> str:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "mode_id rejects explicit null")
    if type(value) is not str:
        raise ContractViolation("INVALID_PARAMETER", "mode_id requires a string")
    if not 1 <= len(value) <= _ID_MAX or any(item not in _IDENTIFIER for item in value):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "mode_id must be 1 to 16 characters from A-Za-z0-9._-",
        )
    return value


def _declared_count(supplied: Mapping[str, Any], count: int) -> None:
    if _COUNT not in supplied:
        return
    value = supplied[_COUNT]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "mode_count rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "mode_count requires an int")
    if value != count:
        raise ContractViolation("INVALID_PARAMETER", "mode_count does not match the supplied modes")


def _outputs(
    contributions: tuple[float, ...],
    numerator: int,
    expected_loss: float,
) -> tuple[OutputValue, ...]:
    rows = tuple(
        (ScalarValue(state="finite", value=contribution, unit="impact"),)
        for contribution in contributions
    )
    return (
        OutputValue(
            output_id="contributions",
            table=TablePayload(
                column_ids=("contribution",),
                columns=(
                    ColumnSpec(column_id="contribution", value_type="finite_float", unit="impact"),
                ),
                rows=rows,
                total_count=len(rows),
                truncated=False,
                row_limit=_ROW_LIMIT,
            ),
        ),
        OutputValue(
            output_id="numerator",
            scalar=ScalarValue(state="finite", value=numerator, unit="count"),
        ),
        OutputValue(
            output_id="expected_loss",
            scalar=ScalarValue(state="finite", value=expected_loss, unit="impact"),
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == RISK_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged additive risk descriptor is missing")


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
