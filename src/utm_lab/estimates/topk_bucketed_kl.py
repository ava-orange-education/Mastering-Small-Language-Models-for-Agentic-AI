"""Full forward KL compared with a top-k residual bucket.

Both rows use stable max-shifted log-softmax at one temperature. Top-k keeps
the largest teacher logits and breaks exact ties by the earliest vocabulary
position. The student keeps those same IDs. Omitted IDs form one residual
bucket through logsumexp, without renormalizing the retained masses. The
residual bucket is absent when k equals the vocabulary width. Losses are
forward KL in nats and are not multiplied by T squared.

C06-M03, pp. 142 and 150, is the public reference. Arithmetic is binary64.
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
from utm_lab.contracts.units import BUCKET_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count
from utm_lab.estimates.causal_nll import _row

_MAX_VOCAB = 4
_MAX_ID = 32
_MAX_LOGIT = 800.0
_MAX_TEMPERATURE = 8.0
_MAX_SCALED = 800.0
_MAX_WORK = 9
_MAX_STORAGE = 18
_MAX_SERIAL = 12
_TOLERANCE = 1e-12
_LABEL = "full versus top-k bucketed forward KL"
_DERIVED_KEYS = ("vocab_size", "element_count")
_RECORDED_ASSUMPTIONS = (
    "Full and bucketed losses are forward KL(teacher||student), in nats, without T-squared scaling.",
    "Stable max-shifted log-softmax is the accepted primitive. Both rows use the same temperature.",
    "Top-k follows descending teacher logits. Exact ties keep the earliest vocabulary position.",
    "The student uses the teacher's retained IDs. Omitted IDs share one residual bucket.",
    "Residual log mass is logsumexp of omitted log-probabilities. Retained masses are not renormalized.",
    "When k equals the vocabulary width the residual bucket is absent. Zero teacher mass contributes zero.",
    "Arithmetic is IEEE-754 binary64. Comparisons use relative and absolute tolerance 1e-12.",
    (
        "Bounds: vocabulary 4; ids 32; logit magnitude 800; temperature 8; scaled logits 800; "
        "selection work is k * vocabulary, at most 9; storage is vocabulary * (3 + k), at most 18; "
        "serialized cells are vocabulary + 2 * k + 3, plus vocabulary when T exceeds 1, at most 12."
    ),
)


class BucketedKlResult(BaseModel):
    """Full KL, top-k bucketed KL, and the retained vocabulary IDs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    teacher_logits: tuple[float, ...]
    student_logits: tuple[float, ...]
    teacher_vocab: tuple[int, ...]
    student_vocab: tuple[int, ...]
    k: StrictInt
    temperature: float
    retained_ids: tuple[int, ...]
    retained_teacher: tuple[float, ...]
    retained_student: tuple[float, ...]
    residual_present: StrictInt
    residual_teacher: float | None
    residual_student: float | None
    full_kl: float
    bucketed_kl: float
    kl_difference: float
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_topk_bucketed_kl(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate a top-k request before any log-softmax."""
    supplied = dict(raw)
    claimed = {key: supplied.pop(key, None) for key in _DERIVED_KEYS}
    for key, value in claimed.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    teacher = _logits(supplied, "teacher_logits")
    student = _logits(supplied, "student_logits")
    teacher_vocab = _vocab(supplied, "teacher_vocab")
    student_vocab = _vocab(supplied, "student_vocab")
    k = _k(supplied)
    temperature = _temperature(supplied)
    _compatible(teacher, student, teacher_vocab, student_vocab, k)
    _bounds(len(teacher_vocab), k, temperature, teacher, student)
    elements = 4 * len(teacher_vocab)
    if claimed["vocab_size"] is not None and claimed["vocab_size"] != len(teacher_vocab):
        raise ContractViolation("INVALID_PARAMETER", "vocab_size does not match the vocabulary")
    if claimed["element_count"] is not None and claimed["element_count"] != elements:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "element_count does not match the supplied inputs",
        )
    return _checked(
        experiment,
        {
            "teacher_logits": teacher,
            "student_logits": student,
            "teacher_vocab": teacher_vocab,
            "student_vocab": student_vocab,
            "k": k,
            "temperature": temperature,
            "vocab_size": len(teacher_vocab),
            "element_count": elements,
        },
    )


def estimate_topk_bucketed_kl(raw: Mapping[str, Any] | None = None) -> BucketedKlResult:
    """Validate one pair of rows, then compare full and bucketed KL."""
    experiment = _descriptor()
    resolved = resolve_topk_bucketed_kl(experiment, {} if raw is None else raw)
    return _estimate(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == BUCKET_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged top-k KL descriptor is missing")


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


def _logits(supplied: Mapping[str, Any], key: str) -> tuple[float, ...]:
    if key not in supplied:
        raise ContractViolation("INVALID_PARAMETER", f"{key} is required")
    value = supplied[key]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", f"{key} rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a sequence")
    if len(value) == 0:
        raise ContractViolation("INVALID_PARAMETER", f"{key} requires a nonempty sequence")
    return tuple(_logit(key, item) for item in value)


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


def _identifier(key: str, item: object) -> int:
    if type(item) is bool or type(item) is not int:
        raise ContractViolation("INVALID_PARAMETER", f"{key} must be nonnegative integers")
    if item < 0 or item > _MAX_ID:
        raise ContractViolation("INVALID_PARAMETER", f"{key} magnitude exceeds the declared bound")
    return item


def _k(supplied: Mapping[str, Any]) -> int:
    if "k" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "k is required")
    value = supplied["k"]
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "k rejects explicit null")
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "k requires an int")
    if value < 1:
        raise ContractViolation("INVALID_PARAMETER", "k must be positive")
    return value


def _temperature(supplied: Mapping[str, Any]) -> float:
    if "temperature" not in supplied:
        raise ContractViolation("INVALID_PARAMETER", "temperature is required")
    item = supplied["temperature"]
    if item is None:
        raise ContractViolation("INVALID_PARAMETER", "temperature rejects explicit null")
    if type(item) is bool or type(item) not in {int, float}:
        raise ContractViolation("INVALID_PARAMETER", "temperature must be a finite number")
    if type(item) is int:
        if abs(item) > _MAX_TEMPERATURE:
            raise ContractViolation("INVALID_PARAMETER", "temperature exceeds the declared bound")
        number = float(item)
    else:
        if not math.isfinite(item):
            raise ContractViolation("INVALID_PARAMETER", "temperature rejects nonfinite values")
        number = 0.0 if item == 0.0 else item
    if number > _MAX_TEMPERATURE:
        raise ContractViolation("INVALID_PARAMETER", "temperature exceeds the declared bound")
    if number <= 0.0:
        raise ContractViolation("INVALID_PARAMETER", "temperature must be positive")
    return number


def _compatible(
    teacher: Sequence[float],
    student: Sequence[float],
    teacher_vocab: Sequence[int],
    student_vocab: Sequence[int],
    k: int,
) -> None:
    if len(student) != len(teacher):
        raise ContractViolation("INVALID_PARAMETER", "student_logits length does not match the teacher row")
    if teacher_vocab != student_vocab:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary order does not match")
    if len(teacher_vocab) != len(teacher):
        raise ContractViolation("INVALID_PARAMETER", "vocabulary width does not match the logit row")
    if k > len(teacher_vocab):
        raise ContractViolation("INVALID_PARAMETER", "k exceeds the vocabulary")


def _bounds(
    vocab: int,
    k: int,
    temperature: float,
    teacher: Sequence[float],
    student: Sequence[float],
) -> None:
    if vocab > _MAX_VOCAB:
        raise ContractViolation("INVALID_PARAMETER", "vocabulary size exceeds the declared bound")
    for row in (teacher, student):
        for logit in row:
            scaled = logit / temperature
            if not math.isfinite(scaled) or abs(scaled) > _MAX_SCALED:
                raise ContractViolation("INVALID_PARAMETER", "scaled logits exceed the declared bound")
    if k * vocab > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "selection work exceeds the declared bound")
    if vocab * (3 + k) > _MAX_STORAGE:
        raise ContractViolation("INVALID_PARAMETER", "intermediate storage exceeds the declared bound")
    extra = vocab if temperature > 1.0 else 0
    if vocab + 2 * k + 3 + extra > _MAX_SERIAL:
        raise ContractViolation("INVALID_PARAMETER", "serialized bucketed KL exceeds the declared bound")


def _estimate(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> BucketedKlResult:
    teacher = tuple(float(item) for item in resolved["teacher_logits"])
    student = tuple(float(item) for item in resolved["student_logits"])
    teacher_vocab = tuple(int(item) for item in resolved["teacher_vocab"])
    student_vocab = tuple(int(item) for item in resolved["student_vocab"])
    k = int(resolved["k"])
    temperature = float(resolved["temperature"])
    log_p = _log_softmax(tuple(item / temperature for item in teacher))
    log_q = _log_softmax(tuple(item / temperature for item in student))
    retained = _selection(teacher, k)
    omitted = tuple(index for index in range(len(teacher)) if index not in set(retained))
    full = _pair_kl(tuple(log_p[index] for index in range(len(teacher))), tuple(log_q[index] for index in range(len(teacher))))
    retained_kl = _pair_kl(
        tuple(log_p[index] for index in retained),
        tuple(log_q[index] for index in retained),
    )
    residual_teacher: float | None = None
    residual_student: float | None = None
    bucketed = retained_kl
    if omitted:
        log_p_other = _logsumexp(tuple(log_p[index] for index in omitted))
        log_q_other = _logsumexp(tuple(log_q[index] for index in omitted))
        residual_teacher = math.exp(log_p_other)
        residual_student = math.exp(log_q_other)
        bucketed = retained_kl + _mass_term(log_p_other, log_q_other)
    full = _snap(full)
    bucketed = _snap(bucketed)
    difference = _snap(full - bucketed)
    _require_finite(full, bucketed, difference, residual_teacher, residual_student)
    retained_ids = tuple(teacher_vocab[index] for index in retained)
    retained_teacher = tuple(math.exp(log_p[index]) for index in retained)
    retained_student = tuple(math.exp(log_q[index]) for index in retained)
    present = 0 if residual_teacher is None else 1
    return BucketedKlResult(
        teacher_logits=teacher,
        student_logits=student,
        teacher_vocab=teacher_vocab,
        student_vocab=student_vocab,
        k=k,
        temperature=temperature,
        retained_ids=retained_ids,
        retained_teacher=retained_teacher,
        retained_student=retained_student,
        residual_present=present,
        residual_teacher=residual_teacher,
        residual_student=residual_student,
        full_kl=full,
        bucketed_kl=bucketed,
        kl_difference=difference,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(
            retained_ids,
            retained_teacher,
            retained_student,
            present,
            residual_teacher,
            residual_student,
            k,
            len(teacher_vocab),
            full,
            bucketed,
            difference,
        ),
    )


def _log_softmax(logits: tuple[float, ...]) -> tuple[float, ...]:
    return _row(logits)[1]


def _logsumexp(values: Sequence[float]) -> float:
    peak = max(values)
    total = 0.0
    for value in values:
        total += math.exp(value - peak)
    return peak + math.log(total)


def _selection(logits: Sequence[float], k: int) -> tuple[int, ...]:
    order = sorted(range(len(logits)), key=lambda index: (-logits[index], index))
    return tuple(order[:k])


def _pair_kl(log_p: Sequence[float], log_q: Sequence[float]) -> float:
    return math.fsum(
        _mass_term(left, right) for left, right in zip(log_p, log_q, strict=True)
    )


def _mass_term(log_p: float, log_q: float) -> float:
    if math.exp(log_p) == 0.0:
        return 0.0
    return math.exp(log_p) * (log_p - log_q)


def _snap(value: float) -> float:
    if abs(value) <= _TOLERANCE:
        return 0.0
    return value


def _require_finite(
    full: float,
    bucketed: float,
    difference: float,
    residual_teacher: float | None,
    residual_student: float | None,
) -> None:
    values = [full, bucketed, difference]
    if residual_teacher is not None and residual_student is not None:
        values.extend((residual_teacher, residual_student))
    if any(not math.isfinite(value) for value in values):
        raise ContractViolation("INVALID_PARAMETER", "bucketed KL arithmetic is not finite")


def _outputs(
    retained_ids: tuple[int, ...],
    retained_teacher: tuple[float, ...],
    retained_student: tuple[float, ...],
    present: int,
    residual_teacher: float | None,
    residual_student: float | None,
    k: int,
    vocab_size: int,
    full: float,
    bucketed: float,
    difference: float,
) -> tuple[OutputValue, ...]:
    residual_rows: tuple[tuple[ScalarValue, ...], ...] = ()
    if residual_teacher is not None and residual_student is not None:
        residual_rows = (
            (
                ScalarValue(state="finite", value=residual_teacher, unit="probability"),
                ScalarValue(state="finite", value=residual_student, unit="probability"),
            ),
        )
    retained_rows = tuple(
        (
            ScalarValue(state="finite", value=index, unit="index"),
            ScalarValue(state="finite", value=token, unit=None),
            ScalarValue(state="finite", value=teacher, unit="probability"),
            ScalarValue(state="finite", value=student, unit="probability"),
        )
        for index, (token, teacher, student) in enumerate(
            zip(retained_ids, retained_teacher, retained_student, strict=True)
        )
    )
    return (
        _count("k", k),
        _count("vocab_size", vocab_size),
        _count("residual_present", present),
        _nats("full_kl", full),
        _nats("bucketed_kl", bucketed),
        _nats("kl_difference", difference),
        _table(
            "retained",
            ("selection_index", "vocab_id", "teacher_probability", "student_probability"),
            ("int", "int", "finite_float", "finite_float"),
            retained_rows,
        ),
        _table(
            "residual",
            ("teacher_mass", "student_mass"),
            ("finite_float", "finite_float"),
            residual_rows,
        ),
    )


def _nats(output_id: str, value: float) -> OutputValue:
    return OutputValue(
        output_id=output_id,
        scalar=ScalarValue(state="finite", value=value, unit="nat"),
    )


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
