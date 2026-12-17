"""Independent checks for full versus top-k bucketed forward KL."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.topk_bucketed_kl import _descriptor as descriptor
from utm_lab.estimates.topk_bucketed_kl import (
    estimate_topk_bucketed_kl,
    resolve_topk_bucketed_kl,
)

_TOLERANCE = 1e-12


def _close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _request(k: int = 1, **overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "teacher_logits": [math.log(3), math.log(2), math.log(1)],
        "student_logits": [math.log(3), math.log(1), math.log(2)],
        "teacher_vocab": [30, 10, 20],
        "student_vocab": [30, 10, 20],
        "k": k,
        "temperature": 1,
    }
    payload.update(overrides)
    return payload


def _block_numerics(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object) -> tuple[float, ...]:
        raise AssertionError("numerical evaluation must not run")

    monkeypatch.setattr("utm_lab.estimates.topk_bucketed_kl._log_softmax", fail)
    monkeypatch.setattr("utm_lab.estimates.topk_bucketed_kl._logsumexp", fail)


def _shape(vocab: int, k: int, temperature: float = 1, logit: float = 0) -> dict[str, object]:
    return {
        "teacher_logits": [logit for _ in range(vocab)],
        "student_logits": [0.0 for _ in range(vocab)],
        "teacher_vocab": list(range(vocab)),
        "student_vocab": list(range(vocab)),
        "k": k,
        "temperature": temperature,
    }


def test_tv06_full_and_bucketed_kl_at_three_widths() -> None:
    full = math.log(2) / 6
    one = estimate_topk_bucketed_kl(_request(1))
    two = estimate_topk_bucketed_kl(_request(2))
    three = estimate_topk_bucketed_kl(_request(3))
    for result in (one, two, three):
        _close(result.full_kl, full)
        assert result.bucketed_kl <= result.full_kl + _TOLERANCE
    assert one.retained_ids == (30,)
    _close(one.retained_teacher[0], 0.5)
    _close(one.retained_student[0], 0.5)
    assert one.residual_present == 1
    _close(one.residual_teacher or 0.0, 0.5)
    _close(one.residual_student or 0.0, 0.5)
    _close(one.bucketed_kl, 0.0)
    _close(one.kl_difference, full)
    assert two.retained_ids == (30, 10)
    _close(two.bucketed_kl, full)
    assert three.retained_ids == (30, 10, 20)
    _close(three.bucketed_kl, full)
    assert three.residual_present == 0
    assert three.residual_teacher is None and three.residual_student is None
    assert one.bucketed_kl <= two.bucketed_kl <= three.bucketed_kl


def test_tv06_alternate_student_ties_and_tiny_tail() -> None:
    altered = estimate_topk_bucketed_kl(
        _request(1, student_logits=[math.log(1), math.log(1), math.log(2)])
    )
    assert altered.retained_ids == (30,)
    _close(altered.bucketed_kl, math.log(4 / 3) / 2)
    wider = [
        estimate_topk_bucketed_kl(
            _request(k, student_logits=[math.log(1), math.log(1), math.log(2)])
        ).bucketed_kl
        for k in (1, 2, 3)
    ]
    assert wider[0] <= wider[1] + _TOLERANCE
    assert wider[1] <= wider[2] + _TOLERANCE
    tied = estimate_topk_bucketed_kl(
        _request(
            2,
            teacher_logits=[1, 1, 0],
            student_logits=[0, 5, 4],
            teacher_vocab=[9, 1, 5],
            student_vocab=[9, 1, 5],
        )
    )
    assert tied.retained_ids == (9, 1)
    tail = estimate_topk_bucketed_kl(
        _request(
            1,
            teacher_logits=[0.0, -40.0],
            student_logits=[0.0, -40.0],
            teacher_vocab=[1, 2],
            student_vocab=[1, 2],
        )
    )
    reference = math.exp(-40.0)
    assert tail.residual_teacher is not None
    assert 1.0 - tail.retained_teacher[0] == 0.0
    assert tail.residual_teacher > 0.0
    _close(tail.residual_teacher, reference)
    _close(tail.residual_student or 0.0, reference)


def test_tv06_integer_logits_match_floating_point_outputs() -> None:
    integers = estimate_topk_bucketed_kl(
        _request(
            1,
            teacher_logits=[1, 0],
            student_logits=[0, 1],
            teacher_vocab=[4, 8],
            student_vocab=[4, 8],
            temperature=1,
        )
    )
    floats = estimate_topk_bucketed_kl(
        _request(
            1,
            teacher_logits=[1.0, 0.0],
            student_logits=[0.0, 1.0],
            teacher_vocab=[4, 8],
            student_vocab=[4, 8],
            temperature=1.0,
        )
    )
    assert integers.retained_ids == floats.retained_ids == (4,)
    _close(integers.full_kl, floats.full_kl)
    _close(integers.bucketed_kl, floats.bucketed_kl)
    _close(integers.kl_difference, floats.kl_difference)


def test_tv06_rejects_malformed_inputs_before_log_softmax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_numerics(monkeypatch)
    experiment = descriptor()
    cases = [
        (_request(teacher_logits=[]), "teacher_logits requires a nonempty sequence"),
        (_request(student_logits=[1.0]), "student_logits length does not match"),
        (_request(teacher_logits=[True, 0.0, 0.0]), "teacher_logits must be finite"),
        (_request(student_logits=["1", 0.0, 0.0]), "student_logits must be finite"),
        (_request(temperature=None), "temperature rejects explicit null"),
        (_request(temperature=float("nan")), "temperature rejects nonfinite"),
        (_request(teacher_logits=[10**400, 0, 0]), "teacher_logits magnitude exceeds"),
        (_request(temperature=0), "temperature must be positive"),
        (_request(temperature=-1), "temperature must be positive"),
        (_request(k=0), "k must be positive"),
        (_request(k=4), "k exceeds the vocabulary"),
        (_request(k=True), "k requires an int"),
        (_request(student_vocab=[20, 10, 30]), "vocabulary order does not match"),
        (_request(teacher_vocab=[30, 30, 20]), "teacher_vocab ids must be unique"),
        (_request(teacher_vocab=[33, 10, 20]), "teacher_vocab magnitude exceeds"),
    ]
    for payload, message in cases:
        with pytest.raises(ContractViolation, match=message):
            resolve_topk_bucketed_kl(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_topk_bucketed_kl(payload)


def test_tv06_accepts_and_rejects_bucketed_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_numerics(monkeypatch)
    experiment = descriptor()
    for payload in (
        _shape(4, 1),
        _shape(1, 1, temperature=8),
        _shape(1, 1, logit=800),
        _shape(3, 3),
        _shape(4, 1),
    ):
        resolve_topk_bucketed_kl(experiment, payload)
    rejected = [
        (_shape(5, 1), "vocabulary size exceeds"),
        (_shape(1, 1, temperature=9), "temperature exceeds"),
        (_shape(1, 1, temperature=0.5, logit=800), "scaled logits exceed"),
        (_shape(4, 3), "selection work exceeds"),
        (_shape(4, 2), "intermediate storage exceeds"),
        (_shape(4, 1, temperature=2), "serialized bucketed KL exceeds"),
    ]
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve_topk_bucketed_kl(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_topk_bucketed_kl(payload)
