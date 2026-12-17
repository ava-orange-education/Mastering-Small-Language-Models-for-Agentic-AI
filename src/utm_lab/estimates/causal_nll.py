"""Causal next-token NLL and predictive entropy.

Logit row i predicts tokens[i+1]. An omitted mask activates every target.
Stable shifted log-softmax, masked reductions, and perplexity are derived.
Arithmetic is IEEE-754 binary64. Limits are enforced before evaluation.
"""

import math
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
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import NLL_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_TOKENS = 8
_MAX_VOCAB = 8
_MAX_ABS_LOGIT = 1000.0
_MAX_INPUT_ELEMENTS = 40
_MAX_WORK = 96
_MAX_OUTPUT_ELEMENTS = 34
_SERIALIZED_CELL_BYTES = 1000
_SERIALIZED_OVERHEAD_BYTES = 8192
_MAX_SERIALIZED_BYTES = 18_000
_LABEL = "deterministic causal next-token NLL and predictive entropy"
_DERIVED_KEYS = ("token_count", "vocab_size")
_OVERFLOW_REASON = "binary64_overflow"
_RECORDED_ASSUMPTIONS = (
    "Logit row i predicts tokens[i+1]. An omitted mask activates every target. A true mask entry is active.",
    "Stable shifted log-softmax, masked reductions, and perplexity are derived. NLL equals -log_p of the target token, in nats.",
    "Entropy sums -p_j * log_p_j over classes with p_j > 0. Zero-mass terms are zero. Ignored rows still return probabilities and entropy.",
    "Perplexity is exp(mean active NLL). Binary64 overflow is unavailable, reason binary64_overflow, with no numeric value.",
    "Arithmetic is IEEE-754 binary64. Approximate comparisons use relative tolerance 1e-12 and absolute tolerance 1e-12.",
    (
        "Bounds: T is 2 through 8; V is 1 through 8; absolute logits at most 1000; "
        "input elements at most 40; work (T-1)*(4*V+2) at most 96; output elements "
        "2*(T-1)*V+(T-1)+active+6 at most 34; serialized bytes are probability cells "
        "* 1000 + 8192, at most 18000."
    ),
)


class ActiveLoss(BaseModel):
    """One active next-token loss."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_index: StrictInt
    target_position: StrictInt
    target_id: StrictInt
    nll: float


class CausalNllResult(BaseModel):
    """Probabilities, entropies, active losses, and the perplexity status."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    probabilities: tuple[tuple[float, ...], ...]
    log_probabilities: tuple[tuple[float, ...], ...]
    entropies: tuple[float, ...]
    losses: tuple[ActiveLoss, ...]
    total_nll: float
    mean_nll: float
    perplexity: float | None
    perplexity_reason: StrictStr | None
    token_count: StrictInt
    vocab_size: StrictInt
    active_count: StrictInt
    tokens: tuple[int, ...]
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_causal_nll(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve one NLL request before any log-softmax."""
    supplied = dict(raw)
    mask_supplied = "mask" in supplied
    raw_mask = supplied.pop("mask", None) if mask_supplied else None
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    if "tokens" in supplied:
        _token_ids(supplied["tokens"])
    if "logits" in supplied:
        _logit_rows(supplied["logits"])
    resolved = _checked(experiment, supplied)
    tokens = _token_ids(resolved["tokens"])
    logits = _logit_rows(resolved["logits"])
    mask = _mask(raw_mask) if mask_supplied else None
    token_count, vocab_size = _structure(tokens, logits, mask)
    if claimed["token_count"] is not None and claimed["token_count"] != token_count:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "token_count does not match the supplied tokens",
        )
    if claimed["vocab_size"] is not None and claimed["vocab_size"] != vocab_size:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "vocab_size does not match the supplied logits",
        )
    _bounds(token_count, vocab_size, mask)
    resolved["token_count"] = token_count
    resolved["vocab_size"] = vocab_size
    checked = _checked(experiment, resolved)
    if mask is not None:
        checked["mask"] = mask
    return checked


def estimate_causal_nll(raw: Mapping[str, Any] | None = None) -> CausalNllResult:
    """Validate raw or resolved inputs, then calculate NLL and entropy."""
    experiment = _descriptor()
    resolved = resolve_causal_nll(experiment, {} if raw is None else raw)
    tokens = _token_ids(resolved["tokens"])
    logits = _logit_rows(resolved["logits"])
    mask = _mask(resolved["mask"]) if "mask" in resolved else None
    token_count, vocab_size = _structure(tokens, logits, mask)
    _bounds(token_count, vocab_size, mask)
    predicted = _predict(logits)
    losses = _losses(tokens, mask, predicted)
    total = 0.0
    for loss in losses:
        total += loss.nll
    mean = total / len(losses)
    perplexity, reason = _perplexity(mean)
    _require_finite(predicted, losses, total, mean)
    probabilities = tuple(row[0] for row in predicted)
    log_probabilities = tuple(row[1] for row in predicted)
    entropies = tuple(row[2] for row in predicted)
    return CausalNllResult(
        probabilities=probabilities,
        log_probabilities=log_probabilities,
        entropies=entropies,
        losses=losses,
        total_nll=total,
        mean_nll=mean,
        perplexity=perplexity,
        perplexity_reason=reason,
        token_count=token_count,
        vocab_size=vocab_size,
        active_count=len(losses),
        tokens=tokens,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            probabilities,
            entropies,
            losses,
            total,
            mean,
            perplexity,
            reason,
            token_count,
            vocab_size,
        ),
    )


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == NLL_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged causal NLL descriptor is missing")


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


def _token_ids(value: object) -> tuple[int, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "tokens rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "tokens requires a list")
    items: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ContractViolation("INVALID_PARAMETER", "token ids must be strict integers")
        items.append(item)
    return tuple(items)


def _logit_rows(value: object) -> tuple[tuple[float, ...], ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "logits rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "logits requires a matrix")
    rows: list[tuple[float, ...]] = []
    width: int | None = None
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", "logits must be rectangular")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", "logits rejects a ragged matrix")
        checked: list[float] = []
        for item in row:
            if type(item) is bool or type(item) not in {int, float}:
                raise ContractViolation("INVALID_PARAMETER", "logits contain a non-number")
            number = float(item)
            if not math.isfinite(number):
                raise ContractViolation("INVALID_PARAMETER", "logits reject nonfinite values")
            if abs(number) > _MAX_ABS_LOGIT:
                raise ContractViolation(
                    "INVALID_PARAMETER",
                    "logits exceed the declared magnitude bound",
                )
            checked.append(number)
        rows.append(tuple(checked))
    return tuple(rows)


def _mask(value: object) -> tuple[bool, ...]:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "mask rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "mask contains a non-boolean")
    items: list[bool] = []
    for item in value:
        if type(item) is not bool:
            raise ContractViolation("INVALID_PARAMETER", "mask contains a non-boolean")
        items.append(item)
    return tuple(items)


def _structure(
    tokens: Sequence[int],
    logits: Sequence[Sequence[float]],
    mask: Sequence[bool] | None,
) -> tuple[int, int]:
    token_count = len(tokens)
    if token_count < 2:
        raise ContractViolation("INVALID_PARAMETER", "sequence length must be at least 2")
    if len(logits) != token_count - 1:
        raise ContractViolation("INVALID_PARAMETER", "logits must have exactly T-1 rows")
    vocab_size = len(logits[0])
    if vocab_size < 1:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary size must be at least 1")
    for token in tokens:
        if token < 0 or token >= vocab_size:
            raise ContractViolation("INVALID_PARAMETER", "token id is outside the vocabulary")
    if mask is not None:
        if len(mask) != token_count - 1:
            raise ContractViolation("INVALID_PARAMETER", "mask length must equal T-1")
        if not any(mask):
            raise ContractViolation("INVALID_PARAMETER", "mask has no active targets")
    return token_count, vocab_size


def _bounds(token_count: int, vocab_size: int, mask: Sequence[bool] | None) -> None:
    if token_count > _MAX_TOKENS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "sequence length exceeds the declared bound",
        )
    if vocab_size > _MAX_VOCAB:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "vocabulary size exceeds the declared bound",
        )
    rows = token_count - 1
    active = rows if mask is None else sum(1 for bit in mask if bit)
    inputs = token_count + rows * vocab_size + (rows if mask is not None else 0)
    work = rows * (4 * vocab_size + 2)
    output = 2 * rows * vocab_size + rows + active + 6
    serialized = rows * vocab_size * _SERIALIZED_CELL_BYTES + _SERIALIZED_OVERHEAD_BYTES
    if inputs > _MAX_INPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "nll inputs exceed the declared element bound")
    if work > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "nll work exceeds the declared bound")
    if output > _MAX_OUTPUT_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "nll output exceeds the declared bound")
    if serialized > _MAX_SERIALIZED_BYTES:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized nll result exceeds the declared bound",
        )


def _predict(
    logits: Sequence[Sequence[float]],
) -> tuple[tuple[tuple[float, ...], tuple[float, ...], float], ...]:
    return tuple(_row(row) for row in logits)


def _row(logits: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    peak = max(logits)
    shifted = tuple(value - peak for value in logits)
    total = 0.0
    for value in shifted:
        total += math.exp(value)
    log_sum = math.log(total)
    log_probabilities = tuple(value - log_sum for value in shifted)
    probabilities = tuple(math.exp(value) for value in log_probabilities)
    entropy = 0.0
    for probability, log_probability in zip(probabilities, log_probabilities, strict=True):
        if probability > 0.0:
            entropy -= probability * log_probability
    return probabilities, log_probabilities, entropy


def _losses(
    tokens: Sequence[int],
    mask: Sequence[bool] | None,
    predicted: Sequence[tuple[tuple[float, ...], tuple[float, ...], float]],
) -> tuple[ActiveLoss, ...]:
    losses: list[ActiveLoss] = []
    for row_index, row in enumerate(predicted):
        if mask is not None and not mask[row_index]:
            continue
        target_id = tokens[row_index + 1]
        losses.append(
            ActiveLoss(
                row_index=row_index,
                target_position=row_index + 1,
                target_id=target_id,
                nll=-row[1][target_id],
            )
        )
    return tuple(losses)


def _perplexity(mean_nll: float) -> tuple[float | None, str | None]:
    try:
        value = math.exp(mean_nll)
    except OverflowError:
        return None, _OVERFLOW_REASON
    if not math.isfinite(value):
        return None, _OVERFLOW_REASON
    return value, None


def _require_finite(
    predicted: Sequence[tuple[tuple[float, ...], tuple[float, ...], float]],
    losses: Sequence[ActiveLoss],
    total: float,
    mean: float,
) -> None:
    finite = math.isfinite(total) and math.isfinite(mean)
    for probabilities, log_probabilities, entropy in predicted:
        finite = finite and math.isfinite(entropy)
        finite = finite and all(math.isfinite(value) for value in probabilities)
        finite = finite and all(math.isfinite(value) for value in log_probabilities)
    finite = finite and all(math.isfinite(loss.nll) for loss in losses)
    if not finite:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "nll arithmetic is outside the supported domain",
        )


def _outputs(
    probabilities: tuple[tuple[float, ...], ...],
    entropies: tuple[float, ...],
    losses: tuple[ActiveLoss, ...],
    total: float,
    mean: float,
    perplexity: float | None,
    reason: str | None,
    token_count: int,
    vocab_size: int,
) -> tuple[OutputValue, ...]:
    probability_rows = tuple(
        (
            ScalarValue(state="finite", value=row_index, unit="index"),
            ScalarValue(state="finite", value=class_index, unit="index"),
            ScalarValue(state="finite", value=probability, unit=None),
        )
        for row_index, row in enumerate(probabilities)
        for class_index, probability in enumerate(row)
    )
    entropy_rows = tuple(
        (
            ScalarValue(state="finite", value=row_index, unit="index"),
            ScalarValue(state="finite", value=entropy, unit="nats"),
        )
        for row_index, entropy in enumerate(entropies)
    )
    loss_rows = tuple(
        (
            ScalarValue(state="finite", value=loss.row_index, unit="index"),
            ScalarValue(state="finite", value=loss.target_position, unit="index"),
            ScalarValue(state="finite", value=loss.target_id, unit=None),
            ScalarValue(state="finite", value=loss.nll, unit="nats"),
        )
        for loss in losses
    )
    status = (
        ScalarValue(state="finite", value=perplexity, unit=None)
        if perplexity is not None
        else ScalarValue(state="unavailable", reason_code=reason, unit=None)
    )
    return (
        _table(
            "probabilities",
            ("row_index", "class_index", "probability"),
            ("int", "int", "finite_float"),
            probability_rows,
        ),
        _table(
            "entropies",
            ("row_index", "entropy"),
            ("int", "finite_float"),
            entropy_rows,
        ),
        _table(
            "active_losses",
            ("row_index", "target_position", "target_id", "nll"),
            ("int", "int", "int", "finite_float"),
            loss_rows,
        ),
        _number("total_nll", total),
        _number("mean_nll", mean),
        _table("perplexity", ("perplexity",), ("tagged_scalar",), ((status,),)),
        _count("token_count", token_count),
        _count("vocab_size", vocab_size),
        _count("active_count", len(losses)),
    )


def _number(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="nats"),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
