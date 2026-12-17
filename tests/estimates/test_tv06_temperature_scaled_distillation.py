"""Independent checks for temperature-scaled distillation loss."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.temperature_scaled_distillation import _descriptor as descriptor
from utm_lab.estimates.temperature_scaled_distillation import (
    estimate_temperature_scaled_distillation,
    resolve_temperature_scaled_distillation,
)

_TOLERANCE = 1e-12


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _fixture(**overrides: object) -> dict[str, object]:
    log_three = math.log(3)
    payload: dict[str, object] = {
        "teacher_logits": [[0.0, 2 * log_three], [log_three, 0.0], [2.0, 0.0]],
        "student_logits": [[0.0, 0.0], [log_three, 0.0], [0.0, 2.0]],
        "teacher_vocab": [10, 20],
        "student_vocab": [10, 20],
        "targets": [20, 10, 20],
        "mask": [True, True, False],
        "temperature": 2,
        "alpha": 0.25,
    }
    payload.update(overrides)
    return payload


def _block_softmax(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object) -> tuple[tuple[float, ...], tuple[float, ...], float]:
        raise AssertionError("loss evaluation must not run")

    monkeypatch.setattr("utm_lab.estimates.temperature_scaled_distillation._row", fail)


def _shape(positions: int, vocab: int, active: int, temperature: float = 1, logit: float = 0) -> dict[str, object]:
    return {
        "teacher_logits": [[logit for _ in range(vocab)] for _ in range(positions)],
        "student_logits": [[logit for _ in range(vocab)] for _ in range(positions)],
        "teacher_vocab": list(range(vocab)),
        "student_vocab": list(range(vocab)),
        "targets": [0 for _ in range(positions)],
        "mask": [index < active for index in range(positions)],
        "temperature": temperature,
        "alpha": 0,
    }


def test_tv06_fixture_kl_kd_ce_and_total() -> None:
    result = estimate_temperature_scaled_distillation(_fixture())
    divergence = 0.25 * math.log(0.5) + 0.75 * math.log(1.5)
    mean_ce = math.log(8 / 3) / 2
    assert result.active_count == 2
    assert result.teacher_vocab == (10, 20)
    assert result.mask == (True, True, False)
    _close(result.mean_kl, divergence / 2)
    _close(result.kd, 2 * divergence)
    _close(result.mean_ce, mean_ce)
    _close(result.total, 0.25 * mean_ce + 0.75 * result.kd)


def test_tv06_alpha_offsets_equal_rows_and_mask() -> None:
    base = estimate_temperature_scaled_distillation(_fixture())
    kd_only = estimate_temperature_scaled_distillation(_fixture(alpha=0))
    ce_only = estimate_temperature_scaled_distillation(_fixture(alpha=1))
    assert kd_only.mean_kl == base.mean_kl
    assert kd_only.kd == base.kd
    assert kd_only.mean_ce == base.mean_ce
    assert ce_only.mean_kl == base.mean_kl
    assert ce_only.mean_ce == base.mean_ce
    _close(kd_only.total, kd_only.kd)
    _close(ce_only.total, ce_only.mean_ce)
    shifted_teacher = [[5.0, 5.0 + 2 * math.log(3)], [math.log(3), 0.0], [2.0, 0.0]]
    teacher_shift = estimate_temperature_scaled_distillation(_fixture(teacher_logits=shifted_teacher))
    _close(teacher_shift.mean_kl, base.mean_kl)
    _close(teacher_shift.kd, base.kd)
    _close(teacher_shift.mean_ce, base.mean_ce)
    shifted_student = [[4.0, 4.0], [math.log(3) + 4.0, 4.0], [0.0, 2.0]]
    student_shift = estimate_temperature_scaled_distillation(_fixture(student_logits=shifted_student))
    _close(student_shift.mean_kl, base.mean_kl)
    _close(student_shift.mean_ce, base.mean_ce)
    _close(student_shift.total, base.total)
    same = estimate_temperature_scaled_distillation(
        _fixture(student_logits=[[0.0, 2 * math.log(3)], [math.log(3), 0.0], [0.0, 2.0]])
    )
    _close(same.mean_kl, 0.0)
    _close(same.kd, 0.0)
    masked = estimate_temperature_scaled_distillation(
        _fixture(
            teacher_logits=[[0.0, 2 * math.log(3)], [math.log(3), 0.0], [7.0, -3.0]],
            student_logits=[[0.0, 0.0], [math.log(3), 0.0], [-4.0, 6.0]],
        )
    )
    _close(masked.mean_kl, base.mean_kl)
    _close(masked.kd, base.kd)
    _close(masked.mean_ce, base.mean_ce)
    _close(masked.total, base.total)


def test_tv06_zero_teacher_mass_stays_finite() -> None:
    result = estimate_temperature_scaled_distillation(
        {
            "teacher_logits": [[0, 800]],
            "student_logits": [[0, 0]],
            "teacher_vocab": [10, 20],
            "student_vocab": [10, 20],
            "targets": [20],
            "mask": [True],
            "temperature": 1,
            "alpha": 0,
        }
    )
    assert result.active_count == 1
    _close(result.mean_kl, math.log(2))
    _close(result.mean_ce, math.log(2))
    assert math.isfinite(result.kd) and math.isfinite(result.total)


def test_tv06_integer_inputs_match_floating_point_outputs() -> None:
    integers = estimate_temperature_scaled_distillation(
        {
            "teacher_logits": [[1, 0]],
            "student_logits": [[1, 0]],
            "teacher_vocab": [10, 20],
            "student_vocab": [10, 20],
            "targets": [10],
            "mask": [True],
            "temperature": 2,
            "alpha": 1,
        }
    )
    floats = estimate_temperature_scaled_distillation(
        {
            "teacher_logits": [[1.0, 0.0]],
            "student_logits": [[1.0, 0.0]],
            "teacher_vocab": [10, 20],
            "student_vocab": [10, 20],
            "targets": [10],
            "mask": [True],
            "temperature": 2.0,
            "alpha": 1.0,
        }
    )
    assert integers.mean_kl == floats.mean_kl
    assert integers.kd == floats.kd
    assert integers.mean_ce == floats.mean_ce
    assert integers.total == floats.total


def test_tv06_rejects_alignment_and_malformed_inputs_before_softmax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_softmax(monkeypatch)
    experiment = descriptor()
    cases = [
        (_fixture(teacher_logits=[]), "teacher_logits requires a nonempty matrix"),
        (_fixture(student_logits=[[0.0], [0.0], [0.0]]), "student_logits shape does not match"),
        (_fixture(teacher_logits=[[0.0, 1.0], [0.0], [0.0, 1.0]]), "teacher_logits rejects a ragged"),
        (_fixture(teacher_logits=[[True, 0.0], [0.0, 0.0], [0.0, 0.0]]), "teacher_logits must be finite"),
        (_fixture(student_logits=[["0", 0.0], [0.0, 0.0], [0.0, 0.0]]), "student_logits must be finite"),
        (_fixture(temperature=None), "temperature rejects explicit null"),
        (_fixture(alpha=float("nan")), "alpha rejects nonfinite"),
        (_fixture(teacher_logits=[[10**400, 0], [0, 0], [0, 0]]), "teacher_logits magnitude exceeds"),
        (_fixture(temperature=0), "temperature must be positive"),
        (_fixture(temperature=-1), "temperature must be positive"),
        (_fixture(alpha=1.1), "alpha is outside the unit interval"),
        (_fixture(alpha=-0.1), "alpha is outside the unit interval"),
        (_fixture(student_vocab=[20, 10]), "vocabulary order does not match"),
        (_fixture(teacher_vocab=[10, 10]), "teacher_vocab ids must be unique"),
        (_fixture(targets=[20, 31, 20]), "target is outside the vocabulary"),
        (_fixture(targets=[31, 10, 20], mask=[False, True, False]), "target is outside the vocabulary"),
        (_fixture(mask=[1, 1, 0]), "mask contains a non-boolean"),
        (_fixture(mask=[False, False, False]), "mask has no active positions"),
        (_fixture(mask=[True]), "mask length does not match"),
        (_fixture(teacher_vocab=[33, 20]), "teacher_vocab magnitude exceeds"),
    ]
    for payload, message in cases:
        with pytest.raises(ContractViolation, match=message):
            resolve_temperature_scaled_distillation(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_temperature_scaled_distillation(payload)


def test_tv06_accepts_and_rejects_distillation_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_softmax(monkeypatch)
    experiment = descriptor()
    admitted = [
        _shape(4, 1, 1),
        _shape(1, 4, 1),
        _shape(1, 1, 1, temperature=8),
        _shape(1, 1, 1, temperature=1, logit=800),
        _shape(4, 3, 1),
        _shape(4, 2, 4),
    ]
    for payload in admitted:
        resolve_temperature_scaled_distillation(experiment, payload)
    rejected = [
        (_shape(5, 1, 1), "position count exceeds"),
        (_shape(1, 5, 1), "vocabulary size exceeds"),
        (_shape(1, 1, 1, temperature=9), "temperature exceeds"),
        (_shape(1, 1, 1, temperature=0.5, logit=800), "scaled logits exceed"),
        (_shape(1, 2, 1, temperature=8), "squared temperature exceeds"),
        (_shape(4, 4, 1), "input elements exceed"),
        (_shape(4, 3, 3), "distillation work exceeds"),
        (_shape(3, 4, 2), "intermediate storage exceeds"),
        (_shape(3, 4, 1), "serialized distillation exceeds"),
    ]
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve_temperature_scaled_distillation(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_temperature_scaled_distillation(payload)
