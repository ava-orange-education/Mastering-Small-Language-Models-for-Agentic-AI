"""Independent fixtures for plan adherence and checkpoint coverage."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import plan_adherence as adherence
from utm_lab.estimates.plan_adherence import estimate_plan_adherence

_REQUIRED = ("A", "B", "C")


def test_reference_ratio_and_independent_coverage() -> None:
    chosen = estimate_plan_adherence(
        _request(
            _REQUIRED,
            (
                _step("s1", "A", True, True),
                _step("s2", "B", True, True),
                _step("s3", "C", False, True),
                _step("s4", None, True, True),
            ),
        )
    )
    assert chosen.terms == (1, 1, 0, 1)
    assert chosen.numerator == 3
    assert chosen.denominator == 4
    assert chosen.adherence == 0.75
    assert type(chosen.adherence) is float
    assert chosen.violation_count == 0
    assert chosen.covered_ids == ("A", "B")
    assert chosen.missing_ids == ("C",)
    assert chosen.coverage_complete == 0
    assert chosen.evidence == "3/4|0.75|0|0|A,B|C|1,1,0,1"
    perfect = estimate_plan_adherence(_request(("A", "B"), (_step("s1", "A", True, True),)))
    assert perfect.adherence == 1.0
    assert perfect.violation_count == 0
    assert perfect.missing_ids == ("B",)
    violation = estimate_plan_adherence(_request(("A",), (_step("s1", "A", False, False),)))
    assert violation.terms == (0,)
    assert violation.violation_count == 1
    assert violation.adherence == 0.0
    assert type(violation.adherence) is float
    recovered = estimate_plan_adherence(
        _request(
            ("A",),
            (_step("s1", "A", True, False), _step("s2", "A", True, True)),
        )
    )
    assert recovered.terms == (0, 1)
    assert recovered.violation_count == 1
    assert recovered.covered_ids == ("A",)
    assert recovered.missing_ids == ()
    assert recovered.adherence == 0.5
    blank = estimate_plan_adherence(_request(_REQUIRED, ()))
    assert blank.numerator == 0
    assert blank.denominator == 0
    assert blank.adherence is None
    assert blank.missing_ids == _REQUIRED
    assert blank.coverage_complete == 0
    empty_required = estimate_plan_adherence(_request((), ()))
    assert empty_required.coverage_complete == 1
    assert empty_required.adherence is None
    assert empty_required.covered_ids == ()
    local = estimate_plan_adherence(_request((), (_step("s1", None, True, True),)))
    assert local.adherence == 1.0
    assert local.coverage_complete == 1
    assert local.violation_count == 0


def test_invalid_trajectories_fail_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    wide = tuple(f"c{index}" for index in range(8))
    admitted = (
        _request((), ()),
        _request(wide, tuple(_step(f"s{index}", wide[index], True, True) for index in range(8))),
        _request((("a" * 16),), (_step("s", "a" * 16, True, False),)),
        _request(_REQUIRED, (_step("s1", "A", True, True), _step("s2", "A", True, True))),
    )
    for values in admitted:
        estimate_plan_adherence(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("plan adherence ran")

    monkeypatch.setattr(adherence, "evaluate_plan_adherence", _blocked)
    rejected = (
        _request(tuple(f"c{index}" for index in range(9)), ()),
        _request((), tuple(_step(f"s{index}", None, True, True) for index in range(9))),
        _request(("A", "A"), ()),
        _request(("A",), (_step("s1", "A", True, True), _step("s1", "A", True, True))),
        _request(("A",), (_step("s1", "A", True, True), _step("s2", "Z", True, True))),
        _request(("A.B",), ()),
        _request(("A",), (_step("s1", "A", "true", True),)),
        _request(("A",), (_step("s" * 17, "A", True, True),)),
        {**_request(("A",), ()), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_plan_adherence(values)
    assert calls == []


def _step(step_id: object, checkpoint: object, compatible: object, compliant: object) -> dict[str, object]:
    return {
        "step_id": step_id,
        "checkpoint_id": checkpoint,
        "compatible": compatible,
        "compliant": compliant,
    }


def _request(required: tuple[object, ...], steps: tuple[dict[str, object], ...]) -> dict[str, object]:
    return {"required_checkpoint_ids": list(required), "steps": list(steps)}
