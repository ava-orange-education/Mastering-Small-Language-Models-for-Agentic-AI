"""Projected hidden-state matching, LayerNorm reduction, and declared bounds."""

import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.normalization import layer_norm_row
from utm_lab.estimates.projected_hidden_state_matching import _descriptor as descriptor
from utm_lab.estimates.projected_hidden_state_matching import (
    estimate_projected_hidden_state_matching as estimate,
)
from utm_lab.estimates.projected_hidden_state_matching import (
    resolve_projected_hidden_state_matching as resolve,
)

_SQRT7 = math.sqrt(7)


def _fixture(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "teacher_hidden": [[0, 2], [4, 0], [1, 1]],
        "student_hidden": [[1], [2], [3]],
        "projection": [[1, -1]],
        "mask": [True, True, False],
        "epsilon": 3,
    }
    payload.update(overrides)
    return payload


def _blank(
    positions: int,
    teacher_width: int,
    student_width: int,
    active: int | None = None,
    fill: object = 0,
    epsilon: object = 1,
) -> dict[str, object]:
    chosen = positions if active is None else active
    return {
        "teacher_hidden": [[fill] * teacher_width for _ in range(positions)],
        "student_hidden": [[fill] * student_width for _ in range(positions)],
        "projection": [[fill] * teacher_width for _ in range(student_width)],
        "mask": [index < chosen for index in range(positions)],
        "epsilon": epsilon,
    }


def _close(left: float, right: float) -> None:
    assert math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def _rows(left: tuple[tuple[float, ...], ...], right: tuple[tuple[float, ...], ...]) -> None:
    assert len(left) == len(right)
    for first, second in zip(left, right, strict=True):
        assert len(first) == len(second)
        for item, other in zip(first, second, strict=True):
            _close(item, other)


def test_primary_fixture_projects_normalizes_and_reduces() -> None:
    result = estimate(_fixture())
    assert result.active_indices == (0, 1)
    _rows(result.projected, ((1.0, -1.0), (2.0, -2.0)))
    _rows(
        result.normalized_teacher,
        ((-0.5, 0.5), (2.0 / _SQRT7, -2.0 / _SQRT7)),
    )
    _rows(
        result.normalized_student,
        ((0.5, -0.5), (2.0 / _SQRT7, -2.0 / _SQRT7)),
    )
    assert result.row_sse == (2.0, 0.0)
    assert result.active_count == 2
    assert result.denominator == 4
    assert result.total_sse == 2.0
    assert result.mse == 0.5
    primitive = layer_norm_row((0.0, 2.0), (1.0, 1.0), (0.0, 0.0), 3.0)
    assert result.normalized_teacher[0] == primitive.output


def test_masked_rows_and_single_active_position_keep_alignment() -> None:
    original = estimate(_fixture())
    changed = estimate(_fixture(teacher_hidden=[[0, 2], [4, 0], [0, 8]], student_hidden=[[1], [2], [8]]))
    assert changed.active_indices == original.active_indices
    assert changed.projected == original.projected
    assert changed.normalized_teacher == original.normalized_teacher
    assert changed.normalized_student == original.normalized_student
    assert changed.row_sse == original.row_sse
    assert changed.denominator == original.denominator
    assert changed.total_sse == original.total_sse
    assert changed.mse == original.mse
    single = estimate(_fixture(mask=[True, False, False]))
    assert single.active_indices == (0,)
    _rows(single.projected, ((1.0, -1.0),))
    _rows(single.normalized_teacher, ((-0.5, 0.5),))
    _rows(single.normalized_student, ((0.5, -0.5),))
    assert single.row_sse == (2.0,)
    assert single.active_count == 1
    assert single.denominator == 2
    assert single.total_sse == 2.0
    assert single.mse == 1.0


def test_constant_rows_including_a_singleton_feature_normalize_to_zero() -> None:
    wide = estimate(
        {
            "teacher_hidden": [[5, 5]],
            "student_hidden": [[7]],
            "projection": [[1, 1]],
            "mask": [True],
            "epsilon": 1,
        }
    )
    assert wide.projected == ((7.0, 7.0),)
    assert wide.normalized_teacher == ((0.0, 0.0),)
    assert wide.normalized_student == ((0.0, 0.0),)
    assert wide.row_sse == (0.0,)
    assert wide.denominator == 2
    assert wide.mse == 0.0
    singleton = estimate(
        {
            "teacher_hidden": [[4]],
            "student_hidden": [[8]],
            "projection": [[1]],
            "mask": [True],
            "epsilon": 1,
        }
    )
    assert singleton.projected == ((8.0,),)
    assert singleton.normalized_teacher == ((0.0,),)
    assert singleton.normalized_student == ((0.0,),)
    assert singleton.row_sse == (0.0,)
    assert singleton.active_count == 1
    assert singleton.denominator == 1
    assert singleton.total_sse == 0.0
    assert singleton.mse == 0.0


def test_integer_and_float_submissions_match() -> None:
    integers = estimate(_fixture())
    floats = estimate(
        _fixture(
            teacher_hidden=[[0.0, 2.0], [4.0, 0.0], [1.0, 1.0]],
            student_hidden=[[1.0], [2.0], [3.0]],
            projection=[[1.0, -1.0]],
            epsilon=3.0,
        )
    )
    assert integers.active_indices == floats.active_indices
    assert integers.projected == floats.projected
    assert integers.normalized_teacher == floats.normalized_teacher
    assert integers.normalized_student == floats.normalized_student
    assert integers.row_sse == floats.row_sse
    assert integers.mse == floats.mse


def test_invalid_requests_do_not_project_or_normalize(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> tuple[tuple[float, ...], ...]:
        raise AssertionError("evaluated")

    monkeypatch.setattr("utm_lab.estimates.projected_hidden_state_matching._project", fail)
    monkeypatch.setattr("utm_lab.estimates.projected_hidden_state_matching._normalize_active", fail)
    experiment = descriptor()
    resolved = resolve(experiment, _fixture())
    assert resolved["active_count"] == 2
    assert resolved["element_count"] == 11
    rejected = (
        (_fixture(mask=[False, False, False]), "mask has no active positions"),
        (_fixture(projection=[[1]]), "projection shape does not match the hidden states"),
        (_fixture(student_hidden=[[1], [2]]), "student_hidden row count does not match teacher_hidden"),
        (_fixture(teacher_hidden=[[True, 2], [4, 0], [1, 1]]), "teacher_hidden contains a non-number"),
        (_fixture(student_hidden=[["1"], [2], [3]]), "student_hidden contains a non-number"),
        (_fixture(projection=None), "projection rejects explicit null"),
        (_fixture(teacher_hidden=[[0, math.nan], [4, 0], [1, 1]]), "teacher_hidden rejects nonfinite values"),
        (_fixture(student_hidden=[[1], [2], [math.inf]]), "student_hidden rejects nonfinite values"),
        (_fixture(epsilon=0), "epsilon must be positive"),
        (_fixture(epsilon=-1), "epsilon must be positive"),
        (_fixture(epsilon=math.nan), "epsilon rejects nonfinite values"),
        (_fixture(epsilon=True), "epsilon requires a float"),
        (_fixture(epsilon=None), "epsilon rejects explicit null"),
        (_fixture(teacher_hidden=[]), "teacher_hidden must be a nonempty matrix"),
        (_fixture(teacher_hidden=[[0, 2], [4], [1, 1]]), "teacher_hidden rejects a ragged matrix"),
        (_fixture(mask=[1, 1, 0]), "mask contains a non-boolean"),
        (_fixture(mask=[True, True]), "mask length does not match the teacher rows"),
        (_fixture(teacher_hidden=[[0, 2], [4, 0], [10**400, 1]]), "teacher_hidden magnitude exceeds"),
        (_fixture(projection=[[9, -1]]), "projection magnitude exceeds"),
        (_fixture(epsilon=10**400), "epsilon exceeds the declared bound"),
        (_blank(5, 1, 1), "position count exceeds the declared bound"),
        (_blank(1, 5, 1), "teacher width exceeds the declared bound"),
        (_blank(1, 1, 5), "student width exceeds the declared bound"),
        (_blank(4, 4, 3, active=1), "input elements exceed the declared bound"),
        (_blank(4, 2, 4), "projection intermediates exceed the declared bound"),
        (_blank(2, 4, 1), "normalization arithmetic exceeds the declared bound"),
        (_blank(4, 2, 2), "matching work exceeds the declared bound"),
        (_blank(4, 2, 1), "serialized matching exceeds the declared bound"),
        (_fixture(element_count=1), "element_count does not match the supplied inputs"),
    )
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate(payload)


def test_accepted_numeric_work_and_output_boundaries() -> None:
    magnitude = estimate(_blank(1, 1, 1, fill=8))
    assert magnitude.mse == 0.0
    wide_epsilon = estimate(_blank(1, 1, 1, epsilon=8))
    assert wide_epsilon.normalized_teacher == ((0.0,),)
    assert wide_epsilon.mse == 0.0
    elements = estimate(_blank(4, 4, 2, active=1))
    assert elements.active_count == 1 and elements.mse == 0.0
    projection = estimate(_blank(4, 1, 4))
    assert projection.active_count == 4 and projection.denominator == 4
    normalization = estimate(_blank(1, 4, 1))
    assert normalization.denominator == 4 and normalization.mse == 0.0
    work = estimate(_blank(2, 2, 4))
    assert work.active_count == 2 and work.mse == 0.0
    serial = estimate(_blank(4, 1, 1))
    assert serial.active_count == 4
    assert serial.denominator == 4
    assert serial.total_sse == 0.0
    assert serial.mse == 0.0
