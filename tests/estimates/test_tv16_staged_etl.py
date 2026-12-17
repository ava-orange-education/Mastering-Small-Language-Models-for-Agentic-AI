"""Independent fixtures for staged ETL commit and quarantine."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import staged_etl_simulation as etl
from utm_lab.estimates.staged_etl_simulation import estimate_staged_etl

_SOURCE = [2, -1, 0]
_STEPS = (
    ("a", 3, True),
    ("b", -2, True),
    ("c", 5, True),
)


def test_commit_quarantine_and_an_unchanged_source() -> None:
    source = [2, -1, 0]
    committed = estimate_staged_etl(_request(source, _STEPS, True))
    assert source == [2, -1, 0]
    assert committed.status == "committed"
    assert committed.committed_values == (8, 5, 6)
    assert committed.validated_ids == ("a", "b", "c")
    assert committed.final_state == "passed"
    assert committed.failure_reason is None
    assert committed.failed_step is None
    assert committed.evidence.startswith("committed|transformed|passed|||a,b,c|")
    stopped = estimate_staged_etl(
        _request(source, (("a", 3, True), ("b", -2, False), ("c", 5, True)), True)
    )
    assert stopped.status == "quarantined"
    assert stopped.attempts == (("a", "passed"), ("b", "failed"))
    assert stopped.validated_ids == ("a",)
    assert stopped.failed_step == "b"
    assert stopped.failure_reason == "step_validation_failed"
    assert stopped.final_state == "not_run"
    assert stopped.committed_values is None
    final = estimate_staged_etl(_request(source, _STEPS, False))
    assert final.status == "quarantined"
    assert final.validated_ids == ("a", "b", "c")
    assert final.failure_reason == "final_validation_failed"
    assert final.failed_step is None
    assert final.committed_values is None
    empty_pass = estimate_staged_etl(_request(source, (), True))
    empty_fail = estimate_staged_etl(_request(source, (), False))
    assert empty_pass.path == "no_transform_needed"
    assert empty_pass.committed_values == (2, -1, 0)
    assert empty_pass.validated_ids == ()
    assert empty_fail.path == "no_transform_needed"
    assert empty_fail.status == "quarantined"
    assert empty_fail.failure_reason == "final_validation_failed"
    assert empty_fail.committed_values is None
    wide = estimate_staged_etl(
        _request(
            [100],
            tuple((f"s{index}", 100, True) for index in range(4)),
            True,
        )
    )
    assert wide.committed_values == (500,)
    repeated = estimate_staged_etl(_request(source, _STEPS, True))
    assert repeated == committed
    assert source == [2, -1, 0]


def test_invalid_steps_fail_before_staging(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _request([-100], (), True),
        _request([100], (("edge", -100, True),), True),
        _request([0] * 8, tuple((f"s{index}", 100, True) for index in range(4)), False),
        _request([2], ((("a" * 16), 0, True),), True),
    )
    for values in admitted:
        estimate_staged_etl(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("staged ETL ran")

    monkeypatch.setattr(etl, "evaluate_staged_etl", _blocked)
    unused = (
        ("a", 3, False),
        ("b", 101, True),
    )
    rejected = (
        _request([], _STEPS, True),
        _request([0] * 9, (), True),
        _request(_SOURCE, tuple((f"s{index}", 0, True) for index in range(5)), True),
        _request([101], (), True),
        _request([-101], (), True),
        _request([True], (), True),
        _request(_SOURCE, (("a.b", 1, True),), True),
        _request(_SOURCE, (("a", 1, True), ("a", 1, True)), True),
        _request(_SOURCE, unused, True),
        {**_request(_SOURCE, _STEPS, True), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_staged_etl(values)
    assert calls == []


def _request(
    source: object,
    steps: tuple[tuple[object, object, object], ...],
    final: object,
) -> dict[str, object]:
    return {
        "source_values": source,
        "steps": [
            {"step_id": step_id, "delta_units": delta, "step_check_passed": passed}
            for step_id, delta, passed in steps
        ],
        "final_check_passed": final,
    }
