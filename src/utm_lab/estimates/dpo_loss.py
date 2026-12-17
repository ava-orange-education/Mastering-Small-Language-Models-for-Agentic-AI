"""Single-pair direct-preference loss on supplied response log-probabilities.

Each array holds natural-log token probabilities for one complete response.
Prompt and padding positions are excluded. An EOS token contributes only when
its log-probability is supplied. Policy and reference lengths match for each
response. Preferred and dispreferred lengths may differ. The reference scores
stay fixed.

Complete-response sums are not length-averaged. The loss is the derived stable
softplus of -z: max(0, -z) + log1p(exp(-abs(z))). Arithmetic is IEEE-754
binary64, including legitimate underflow of exp(-abs(z)) to zero.

C04-M07, pp. 107-108, and correction PC-108 are the public references.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import DPO_EXPERIMENT_ID

_MAX_RESPONSE_LENGTH = 3
_MAX_AGGREGATE = 8
_MAX_MAGNITUDE = 1000.0
_MAX_BETA = 4.0
_MAX_SUM = 2000.0
_MAX_DELTA = 2000.0
_MAX_Z = 2000.0
_MAX_WORK = 20
_MAX_ELEMENTS = 35
_SERIALIZED_CELL_BYTES = 100
_SERIALIZED_OVERHEAD_BYTES = 2_000
_LABEL = "deterministic single-pair DPO loss diagnostic"
_LOG_KEYS = (
    "preferred_policy",
    "preferred_reference",
    "dispreferred_policy",
    "dispreferred_reference",
)
_DERIVED_KEYS = ("preferred_length", "dispreferred_length", "aggregate_length")
_RECORDED_ASSUMPTIONS = (
    "Inputs are response-token natural-log probabilities, excluding prompt and padding.",
    "EOS contributes only when its log-probability is explicitly supplied.",
    "Policy and reference lengths match for each response. Preferred and dispreferred lengths may differ.",
    "Complete-response log-probabilities are summed without length averaging.",
    "The reference scores stay fixed. Only the supplied scores are evaluated.",
    "z = beta * delta. Loss is the derived stable softplus max(0, -z) + log1p(exp(-abs(z))).",
    "Arithmetic is IEEE-754 binary64. Legitimate underflow in the stable loss remains zero.",
    "C04-M07 and correction PC-108 are the public references for the single-pair loss.",
    (
        "Bounds: 3 tokens per response; 8 tokens in aggregate; log-probability "
        "magnitude at most 1000; beta at most 4; response sums, delta, and z "
        "at most 2000 in magnitude; work is aggregate + 4 * int(beta), at most 20; "
        "serialized elements are 4 * aggregate + int(beta), at most 35."
    ),
)


class DpoLossResult(BaseModel):
    """Complete-response sums, margins, and the stable single-pair loss."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preferred_policy_sum: float
    preferred_reference_sum: float
    dispreferred_policy_sum: float
    dispreferred_reference_sum: float
    preferred_relative: float
    dispreferred_relative: float
    delta: float
    z: float
    loss: float
    beta: float
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_dpo_loss(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate scores and margins before any loss evaluation."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    logs = {key: _logs(key, supplied[key]) for key in _LOG_KEYS if key in supplied}
    for key in _LOG_KEYS:
        if key not in supplied:
            raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
        supplied[key] = logs[key]
    if "beta" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "beta is required")
    beta = _beta(supplied["beta"])
    supplied["beta"] = beta
    _aligned(logs["preferred_policy"], logs["preferred_reference"], "preferred")
    _aligned(logs["dispreferred_policy"], logs["dispreferred_reference"], "dispreferred")
    resolved = _checked(experiment, supplied)
    beta = _beta(resolved["beta"])
    parsed = {key: _logs(key, resolved[key]) for key in _LOG_KEYS}
    margins = _margins(parsed, beta)
    _bounds(parsed, beta, margins)
    preferred_length = len(parsed["preferred_policy"])
    dispreferred_length = len(parsed["dispreferred_policy"])
    aggregate = sum(len(parsed[key]) for key in _LOG_KEYS)
    counts = {
        "preferred_length": preferred_length,
        "dispreferred_length": dispreferred_length,
        "aggregate_length": aggregate,
    }
    for key, value in counts.items():
        if claimed[key] is not None and claimed[key] != value:
            raise ContractViolation(
                "INVALID_PARAMETER",
                f"{key} does not match the supplied responses",
            )
    checked = _checked(experiment, {**resolved, **counts})
    return checked


def estimate_dpo_loss(raw: Mapping[str, Any] | None = None) -> DpoLossResult:
    """Validate a single pair, then evaluate the stable loss."""
    experiment = _descriptor()
    resolved = resolve_dpo_loss(experiment, {} if raw is None else raw)
    return _evaluate(experiment, resolved)


def stable_dpo_loss(z: float) -> float:
    """Return max(0, -z) + log1p(exp(-abs(z))) in binary64."""
    return _loss(z)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == DPO_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged DPO descriptor is missing")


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


def _logs(name: str, value: object) -> tuple[float, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{name} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a list")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{name} requires a nonempty list")
    items: list[float] = []
    for item in value:
        if type(item) is not float:
            raise ContractViolation("INVALID_PARAMETER", f"{name} must be floats")
        if not math.isfinite(item):
            raise ContractViolation("INVALID_PARAMETER", f"{name} rejects nonfinite values")
        if item > 0.0:
            raise ContractViolation("INVALID_PARAMETER", f"{name} must be nonpositive")
        items.append(0.0 if item == 0.0 else item)
    return tuple(items)


def _beta(value: object) -> float:
    if type(value) is not float:
        raise ContractViolation("INVALID_PARAMETER", "beta requires a float")
    if not math.isfinite(value):
        raise ContractViolation("INVALID_PARAMETER", "beta rejects nonfinite values")
    if value <= 0.0:
        raise ContractViolation("INVALID_PARAMETER", "beta must be positive")
    return value


def _aligned(policy: Sequence[float], reference: Sequence[float], response: str) -> None:
    if len(policy) != len(reference):
        raise ContractViolation(
            "INVALID_PARAMETER",
            f"{response} policy and reference lengths differ",
        )


def _margins(logs: Mapping[str, Sequence[float]], beta: float) -> dict[str, float]:
    sums = {key: math.fsum(logs[key]) for key in _LOG_KEYS}
    preferred_relative = sums["preferred_policy"] - sums["preferred_reference"]
    dispreferred_relative = sums["dispreferred_policy"] - sums["dispreferred_reference"]
    delta = preferred_relative - dispreferred_relative
    return {
        "preferred_policy_sum": sums["preferred_policy"],
        "preferred_reference_sum": sums["preferred_reference"],
        "dispreferred_policy_sum": sums["dispreferred_policy"],
        "dispreferred_reference_sum": sums["dispreferred_reference"],
        "preferred_relative": preferred_relative,
        "dispreferred_relative": dispreferred_relative,
        "delta": delta,
        "z": beta * delta,
    }


def _bounds(
    logs: Mapping[str, Sequence[float]],
    beta: float,
    margins: Mapping[str, float],
) -> None:
    lengths = [len(logs[key]) for key in _LOG_KEYS]
    aggregate = sum(lengths)
    if any(length > _MAX_RESPONSE_LENGTH for length in lengths):
        raise ContractViolation("INVALID_PARAMETER", "response length exceeds the declared bound")
    if aggregate > _MAX_AGGREGATE:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "aggregate response length exceeds the declared bound",
        )
    if any(abs(item) > _MAX_MAGNITUDE for key in _LOG_KEYS for item in logs[key]):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "log-probability magnitude exceeds the declared bound",
        )
    if beta > _MAX_BETA:
        raise ContractViolation("INVALID_PARAMETER", "beta exceeds the declared bound")
    if any(abs(margins[f"{key}_sum"]) > _MAX_SUM for key in _LOG_KEYS):
        raise ContractViolation("INVALID_PARAMETER", "response sum exceeds the declared bound")
    if abs(margins["delta"]) > _MAX_DELTA:
        raise ContractViolation("INVALID_PARAMETER", "preference margin exceeds the declared bound")
    if abs(margins["z"]) > _MAX_Z:
        raise ContractViolation("INVALID_PARAMETER", "scaled margin exceeds the declared bound")
    if _elements(aggregate, beta) > _MAX_ELEMENTS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized preference exceeds the declared bound",
        )
    if _work(aggregate, beta) > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "preference work exceeds the declared bound")


def _work(aggregate: int, beta: float) -> int:
    return aggregate + 4 * int(beta)


def _elements(aggregate: int, beta: float) -> int:
    return 4 * aggregate + int(beta)


def _loss(z: float) -> float:
    return max(0.0, -z) + math.log1p(math.exp(-abs(z)))


def _evaluate(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> DpoLossResult:
    parsed = {key: tuple(resolved[key]) for key in _LOG_KEYS}
    beta = resolved["beta"]
    margins = _margins(parsed, beta)
    loss = _loss(margins["z"])
    return DpoLossResult(
        preferred_policy_sum=margins["preferred_policy_sum"],
        preferred_reference_sum=margins["preferred_reference_sum"],
        dispreferred_policy_sum=margins["dispreferred_policy_sum"],
        dispreferred_reference_sum=margins["dispreferred_reference_sum"],
        preferred_relative=margins["preferred_relative"],
        dispreferred_relative=margins["dispreferred_relative"],
        delta=margins["delta"],
        z=margins["z"],
        loss=loss,
        beta=beta,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(margins, loss),
    )


def _outputs(margins: Mapping[str, float], loss: float) -> tuple[OutputValue, ...]:
    values = (
        ("preferred_policy_sum", margins["preferred_policy_sum"]),
        ("preferred_reference_sum", margins["preferred_reference_sum"]),
        ("dispreferred_policy_sum", margins["dispreferred_policy_sum"]),
        ("dispreferred_reference_sum", margins["dispreferred_reference_sum"]),
        ("preferred_relative", margins["preferred_relative"]),
        ("dispreferred_relative", margins["dispreferred_relative"]),
        ("delta", margins["delta"]),
        ("z", margins["z"]),
        ("loss", loss),
    )
    return tuple(
        OutputValue(
            output_id=output_id,
            scalar=ScalarValue(state="finite", value=value, unit="nat"),
        )
        for output_id, value in values
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
