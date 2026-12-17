"""Temperature-scaled forward KL distillation with a hard-label cross-entropy.

Teacher and student vocabularies must agree in order. Targets are vocabulary
IDs, not column positions. A true mask entry is active. Stable max-shifted
log-softmax is the accepted causal next-token primitive. Forward KL drops
zero teacher mass. Cross-entropy uses student log-softmax at temperature 1.
Both reductions use the same active rows. Losses are natural-log nats.
Arithmetic is IEEE-754 binary64.

C06-M02, pp. 141-144, and C06-W01, pp. 139-141, are the public references.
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
from utm_lab.contracts.records import ColumnSpec, OutputValue, TablePayload
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import DISTILLATION_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count
from utm_lab.estimates.causal_nll import _row

_MAX_POSITIONS = 4
_MAX_VOCAB = 4
_MAX_ID = 32
_MAX_LOGIT = 800.0
_MAX_TEMPERATURE = 8.0
_MAX_SCALED = 800.0
_MAX_T2 = 64
_MAX_ELEMENTS = 38
_MAX_WORK = 32
_MAX_STORAGE = 48
_MAX_SERIAL = 15
_TOLERANCE = 1e-12
_LABEL = "temperature-scaled forward KL distillation loss"
_DERIVED_KEYS = ("positions", "vocab_size", "active_count", "element_count")
_RECORDED_ASSUMPTIONS = (
    "Forward KL is KL(teacher||student). Zero teacher probability mass contributes zero.",
    "Stable max-shifted log-softmax is the accepted primitive. CE uses student logits at temperature 1.",
    "Vocabulary lists must agree in order. Targets are vocabulary IDs, not column indexes.",
    "A true mask entry is active. Every target is validated. Reductions use the active rows only.",
    "KD multiplies the mean KL by T**2. Total loss is alpha*mean_CE + (1-alpha)*KD.",
    "Losses are natural logarithms, in nats. Arithmetic is IEEE-754 binary64.",
    (
        "Bounds: 4 positions, vocabulary 4, ids 32, logit magnitude 800, temperature 8, "
        "scaled logits 800; T**2 * vocabulary at most 64; 38 input elements; "
        "work is active * 4 * vocabulary, at most 32; storage is 2 * positions * vocabulary "
        "plus that work, at most 48; serialized cells are positions + 2 * vocabulary + 5, at most 15."
    ),
)


class DistillationResult(BaseModel):
    """Active-row distillation losses for one temperature and mixture weight."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    teacher_logits: tuple[tuple[float, ...], ...]
    student_logits: tuple[tuple[float, ...], ...]
    teacher_vocab: tuple[int, ...]
    student_vocab: tuple[int, ...]
    targets: tuple[int, ...]
    mask: tuple[bool, ...]
    temperature: float
    alpha: float
    active_count: StrictInt
    mean_kl: float
    kd: float
    mean_ce: float
    total: float
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_temperature_scaled_distillation(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate distillation inputs before any log-softmax."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    teacher = _matrix(supplied, "teacher_logits")
    student = _matrix(supplied, "student_logits")
    teacher_vocab = _vocab(supplied, "teacher_vocab")
    student_vocab = _vocab(supplied, "student_vocab")
    targets = _targets(supplied)
    mask = _mask(supplied)
    temperature = _temperature(supplied)
    alpha = _alpha(supplied)
    _compatible(teacher, student, teacher_vocab, student_vocab, targets, mask)
    active = sum(1 for bit in mask if bit)
    _bounds(teacher, student, temperature, active)
    positions = len(teacher)
    vocab_size = len(teacher_vocab)
    elements = _elements(positions, vocab_size)
    if claimed["positions"] is not None and claimed["positions"] != positions:
        raise ContractViolation("INVALID_PARAMETER", "positions does not match the logit rows")
    if claimed["vocab_size"] is not None and claimed["vocab_size"] != vocab_size:
        raise ContractViolation("INVALID_PARAMETER", "vocab_size does not match the logit width")
    if claimed["active_count"] is not None and claimed["active_count"] != active:
        raise ContractViolation("INVALID_PARAMETER", "active_count does not match the mask")
    if claimed["element_count"] is not None and claimed["element_count"] != elements:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "element_count does not match the supplied inputs",
        )
    checked = _checked(
        experiment,
        {
            "teacher_logits": teacher,
            "student_logits": student,
            "teacher_vocab": teacher_vocab,
            "student_vocab": student_vocab,
            "targets": targets,
            "temperature": temperature,
            "alpha": alpha,
            "positions": positions,
            "vocab_size": vocab_size,
            "active_count": active,
            "element_count": elements,
        },
    )
    checked["mask"] = mask
    return checked


def estimate_temperature_scaled_distillation(
    raw: Mapping[str, Any] | None = None,
) -> DistillationResult:
    """Validate a distillation request, then reduce the active rows."""
    experiment = _descriptor()
    resolved = resolve_temperature_scaled_distillation(experiment, {} if raw is None else raw)
    return _estimate(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == DISTILLATION_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged distillation descriptor is missing")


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


def _matrix(supplied: Mapping[str, Any], key: str) -> tuple[tuple[float, ...], ...]:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a matrix")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a nonempty matrix")
    width: int | None = None
    rows: list[tuple[float, ...]] = []
    for row in value:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires a matrix")
        if len(row) == 0:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires a nonempty matrix")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects a ragged matrix")
        rows.append(tuple(_logit(key, item) for item in row))
    return tuple(rows)


def _logit(key: str, item: object) -> float:
    if type(item) is bool or type(item) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be finite numbers")
    if type(item) is int:
        if abs(item) > _MAX_LOGIT:
            raise ContractViolation("INVALID_PARAMETER", f"{key} magnitude exceeds the declared bound")
        number = float(item)
    else:
        if not math.isfinite(item):
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects nonfinite values")
        if abs(item) > _MAX_LOGIT:
            raise ContractViolation("INVALID_PARAMETER", f"{key} magnitude exceeds the declared bound")
        number = item
    return 0.0 if number == 0.0 else number


def _vocab(supplied: Mapping[str, Any], key: str) -> tuple[int, ...]:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a sequence")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a nonempty sequence")
    items = tuple(_identifier(key, item) for item in value)
    if len(set(items)) != len(items):
        raise ContractViolation("INVALID_PARAMETER", f"{key} ids must be unique")
    return items


def _targets(supplied: Mapping[str, Any]) -> tuple[int, ...]:
    if "targets" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "targets is required")
    value = supplied["targets"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "targets rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "targets requires a sequence")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "targets requires a nonempty sequence")
    return tuple(_identifier("targets", item) for item in value)


def _identifier(key: str, item: object) -> int:
    if type(item) is bool or type(item) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be nonnegative integers")
    if item < 0 or item > _MAX_ID:
        raise ContractViolation("INVALID_PARAMETER", f"{key} magnitude exceeds the declared bound")
    return item


def _mask(supplied: Mapping[str, Any]) -> tuple[bool, ...]:
    if "mask" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "mask is required")
    value = supplied["mask"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "mask rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "mask requires a sequence")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", "mask requires a nonempty sequence")
    items: list[bool] = []
    for item in value:
        if type(item) is not bool:
            raise ContractViolation("INVALID_PARAMETER", "mask contains a non-boolean")
        items.append(item)
    return tuple(items)


def _temperature(supplied: Mapping[str, Any]) -> float:
    number = _scalar(supplied, "temperature")
    if number > _MAX_TEMPERATURE:
        raise ContractViolation("INVALID_PARAMETER", "temperature exceeds the declared bound")
    if number <= 0.0:
        raise ContractViolation("INVALID_PARAMETER", "temperature must be positive")
    return number


def _alpha(supplied: Mapping[str, Any]) -> float:
    number = _scalar(supplied, "alpha")
    if number < 0.0 or number > 1.0:
        raise ContractViolation("INVALID_PARAMETER", "alpha is outside the unit interval")
    return number


def _scalar(supplied: Mapping[str, Any], key: str) -> float:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    item = supplied[key]
    if item is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if type(item) is bool or type(item) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be a finite number")
    if type(item) is int:
        limit = _MAX_TEMPERATURE if key == "temperature" else 1
        if abs(item) > limit:
            message = (
                "temperature exceeds the declared bound"
                if key == "temperature"
                else "alpha is outside the unit interval"
            )
            raise ContractViolation("INVALID_PARAMETER", message)
        number = float(item)
    else:
        if not math.isfinite(item):
            raise ContractViolation("INVALID_PARAMETER", f"{key} rejects nonfinite values")
        number = 0.0 if item == 0.0 else item
    return number


def _compatible(
    teacher: Sequence[Sequence[float]],
    student: Sequence[Sequence[float]],
    teacher_vocab: Sequence[int],
    student_vocab: Sequence[int],
    targets: Sequence[int],
    mask: Sequence[bool],
) -> None:
    if len(student) != len(teacher) or any(
        len(row) != len(teacher[0]) for row in student
    ):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "student_logits shape does not match the teacher matrix",
        )
    if teacher_vocab != student_vocab:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary order does not match")
    if len(teacher_vocab) != len(teacher[0]):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "vocabulary width does not match the logit matrix",
        )
    if len(targets) != len(teacher) or len(mask) != len(teacher):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "targets length does not match the logit rows"
            if len(targets) != len(teacher)
            else "mask length does not match the logit rows",
        )
    known = set(teacher_vocab)
    for target in targets:
        if target not in known:
            raise ContractViolation("INVALID_PARAMETER", "target is outside the vocabulary")
    if not any(mask):
        raise ContractViolation("INVALID_PARAMETER", "mask has no active positions")


def _bounds(
    teacher: Sequence[Sequence[float]],
    student: Sequence[Sequence[float]],
    temperature: float,
    active: int,
) -> None:
    positions = len(teacher)
    vocab = len(teacher[0])
    if positions > _MAX_POSITIONS:
        raise ContractViolation("INVALID_PARAMETER", "position count exceeds the declared bound")
    if vocab > _MAX_VOCAB:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary size exceeds the declared bound")
    for matrix in (teacher, student):
        for row in matrix:
            for logit in row:
                scaled = logit / temperature
                if not math.isfinite(scaled) or abs(scaled) > _MAX_SCALED:
                    raise ContractViolation(
                        "INVALID_PARAMETER",
                        "scaled logits exceed the declared bound",
                    )
    if temperature * temperature * vocab > _MAX_T2:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "squared temperature exceeds the declared bound",
        )
    if _elements(positions, vocab) > _MAX_ELEMENTS:
        raise ContractViolation("INVALID_PARAMETER", "input elements exceed the declared bound")
    scratch = active * 4 * vocab
    if scratch > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "distillation work exceeds the declared bound")
    if 2 * positions * vocab + scratch > _MAX_STORAGE:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "intermediate storage exceeds the declared bound",
        )
    if positions + 2 * vocab + 5 > _MAX_SERIAL:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized distillation exceeds the declared bound",
        )


def _elements(positions: int, vocab: int) -> int:
    return 2 * positions * vocab + 2 * vocab + 2 * positions


def _estimate(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> DistillationResult:
    teacher = tuple(tuple(float(item) for item in row) for row in resolved["teacher_logits"])
    student = tuple(tuple(float(item) for item in row) for row in resolved["student_logits"])
    teacher_vocab = tuple(int(item) for item in resolved["teacher_vocab"])
    student_vocab = tuple(int(item) for item in resolved["student_vocab"])
    targets = tuple(int(item) for item in resolved["targets"])
    mask = tuple(bool(item) for item in resolved["mask"])
    temperature = float(resolved["temperature"])
    alpha = float(resolved["alpha"])
    kl_values, ce_values = _active_terms(teacher, student, teacher_vocab, targets, mask, temperature)
    mean_kl = _nonnegative(math.fsum(kl_values) / len(kl_values))
    mean_ce = _nonnegative(math.fsum(ce_values) / len(ce_values))
    kd = _nonnegative(temperature * temperature * mean_kl)
    total = _nonnegative(alpha * mean_ce + (1.0 - alpha) * kd)
    _require_finite(mean_kl, kd, mean_ce, total)
    return DistillationResult(
        teacher_logits=teacher,
        student_logits=student,
        teacher_vocab=teacher_vocab,
        student_vocab=student_vocab,
        targets=targets,
        mask=mask,
        temperature=temperature,
        alpha=alpha,
        active_count=len(kl_values),
        mean_kl=mean_kl,
        kd=kd,
        mean_ce=mean_ce,
        total=total,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            teacher_vocab,
            student_vocab,
            mask,
            len(kl_values),
            mean_kl,
            kd,
            mean_ce,
            total,
        ),
    )


def _active_terms(
    teacher: Sequence[Sequence[float]],
    student: Sequence[Sequence[float]],
    vocab: Sequence[int],
    targets: Sequence[int],
    mask: Sequence[bool],
    temperature: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    kl_values: list[float] = []
    ce_values: list[float] = []
    columns = {token: index for index, token in enumerate(vocab)}
    for teacher_row, student_row, target, active in zip(
        teacher, student, targets, mask, strict=True
    ):
        if not active:
            continue
        kl_values.append(_forward_kl(teacher_row, student_row, temperature))
        ce_values.append(_cross_entropy(student_row, columns[target]))
    return tuple(kl_values), tuple(ce_values)


def _forward_kl(
    teacher_row: Sequence[float],
    student_row: Sequence[float],
    temperature: float,
) -> float:
    teacher_scaled = tuple(logit / temperature for logit in teacher_row)
    student_scaled = tuple(logit / temperature for logit in student_row)
    predicted = _row(teacher_scaled)
    probabilities = predicted[0]
    log_teacher = predicted[1]
    log_student = _row(student_scaled)[1]
    total = 0.0
    for probability, log_p, log_q in zip(probabilities, log_teacher, log_student, strict=True):
        if probability > 0.0:
            total += probability * (log_p - log_q)
    return total


def _cross_entropy(student_row: Sequence[float], column: int) -> float:
    return -_row(student_row)[1][column]


def _nonnegative(value: float) -> float:
    if value < 0.0 and abs(value) <= _TOLERANCE:
        return 0.0
    return value


def _require_finite(mean_kl: float, kd: float, mean_ce: float, total: float) -> None:
    if any(not math.isfinite(value) for value in (mean_kl, kd, mean_ce, total)):
        raise ContractViolation("INVALID_PARAMETER", "distillation arithmetic is not finite")


def _outputs(
    teacher_vocab: tuple[int, ...],
    student_vocab: tuple[int, ...],
    mask: tuple[bool, ...],
    active_count: int,
    mean_kl: float,
    kd: float,
    mean_ce: float,
    total: float,
) -> tuple[OutputValue, ...]:
    return (
        _count("active_count", active_count),
        _nats("mean_kl", mean_kl),
        _nats("kd", kd),
        _nats("mean_ce", mean_ce),
        _nats("total", total),
        _id_table("teacher_vocab", teacher_vocab),
        _id_table("student_vocab", student_vocab),
        _mask_table(mask),
    )


def _nats(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="nat"),
    )


def _id_table(output_id: str, vocab: tuple[int, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=token, unit=None),
        )
        for index, token in enumerate(vocab)
    )
    return _table(output_id, ("column_index", "vocab_id"), ("int", "int"), rows)


def _mask_table(mask: tuple[bool, ...]) -> OutputValue:
    rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=1 if bit else 0, unit=None),
        )
        for index, bit in enumerate(mask)
    )
    return _table("mask", ("position", "active"), ("int", "int"), rows)


def _table(
    output_id: str,
    column_ids: tuple[str, ...],
    value_types: tuple[str, ...],
    rows: tuple[tuple[ScalarValue, ...], ...],
) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        table=TablePayload(
            column_ids=column_ids,
            columns=tuple(
                ColumnSpec(column_id=column_id, value_type=value_type, unit=None)  # type: ignore[arg-type]
                for column_id, value_type in zip(column_ids, value_types, strict=True)
            ),
            rows=rows,
            total_count=len(rows),
            truncated=False,
            row_limit=64,
        ),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
