"""Independent fixtures for logical-tick FIFO continuous batching."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import continuous_batching_simulation as batching
from utm_lab.estimates.continuous_batching_simulation import (
    estimate_continuous_batching,
)

_REFERENCE = (("A", 0, 3), ("B", 0, 1), ("C", 1, 2), ("D", 1, 1))
_FULL = (
    "7|2|0:A,B/A,B/B;1:C/A,C/;2:/A,C/A,C;3:D/D/D|"
    "A:completed:0:0:2;B:completed:0:0:0;C:completed:1:1:2;D:completed:3:3:3"
)


def test_two_slots_finish_every_request_and_a_short_horizon_leaves_d_queued() -> None:
    full = estimate_continuous_batching(_values(4, 2, _REFERENCE))
    assert full.total_emitted == 7
    assert full.peak_active == 2
    assert full.admissions == (("A", "B"), ("C",), (), ("D",))
    assert full.emissions == (("A", "B"), ("A", "C"), ("A", "C"), ("D",))
    assert full.completions == (("B",), (), ("A", "C"), ("D",))
    assert full.statuses == ("completed", "completed", "completed", "completed")
    assert full.admission_ticks == (0, 0, 1, 3)
    assert full.first_token_ticks == (0, 0, 1, 3)
    assert full.final_token_ticks == (2, 0, 2, 3)
    assert full.evidence == _FULL
    short = estimate_continuous_batching(_values(2, 2, _REFERENCE))
    assert short.total_emitted == 4
    assert short.peak_active == 2
    assert short.statuses == ("active", "completed", "active", "queued")
    assert short.final_token_ticks == (None, 0, None, None)
    assert short.admission_ticks == (0, 0, 1, None)
    assert short.evidence == (
        "4|2|0:A,B/A,B/B;1:C/A,C/|"
        "A:active:0:0:not_reached;B:completed:0:0:0;"
        "C:active:1:1:not_reached;D:queued:not_reached:not_reached:not_reached"
    )


def test_empty_input_idle_ticks_and_stable_ties() -> None:
    empty = estimate_continuous_batching(_values(2, 1, ()))
    assert empty.total_emitted == 0
    assert empty.peak_active == 0
    assert empty.admissions == ((), ())
    assert empty.evidence == "0|0|0://;1://|"
    idle = estimate_continuous_batching(_values(3, 1, (("A", 0, 1),)))
    assert idle.total_emitted == 1
    assert idle.peak_active == 1
    assert idle.admissions == (("A",), (), ())
    assert idle.emissions == (("A",), (), ())
    assert idle.completions == (("A",), (), ())
    assert idle.statuses == ("completed",)
    tied = estimate_continuous_batching(_values(1, 1, (("A", 0, 1), ("B", 0, 1))))
    assert tied.admissions == (("A",),)
    assert tied.emissions == (("A",),)
    assert tied.completions == (("A",),)
    assert tied.statuses == ("completed", "queued")
    assert tied.admission_ticks == (0, None)


def test_malformed_batches_fail_before_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _values(1, 1, ()),
        _values(16, 2, (("A", 15, 1),)),
        _values(1, 1, tuple((f"r{index}", 0, 16) for index in range(4))),
    )
    for values in admitted:
        estimate_continuous_batching(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("batch simulation ran")

    monkeypatch.setattr(batching, "evaluate_continuous_batching", _blocked)
    rejected = (
        _values(0, 1, ()),
        _values(1, 0, ()),
        _values(16, 3, ()),
        _values(4, 2, (("A", 0, 1), ("A", 1, 1))),
        _values(4, 2, (("B", 1, 1), ("A", 0, 1))),
        _values(4, 2, (("A", 4, 1),)),
        _values(4, 2, (("A", -1, 1),)),
        _values(4, 2, (("A", 0, 0),)),
        _values(4, 2, (("A", 0, 17),)),
        _values(1, 1, tuple((f"r{index}", 0, 16) for index in range(5))),
        _values(1, 1, tuple((f"r{index}", 0, 1) for index in range(9))),
        _values(4, 2, (("A", 0, True),)),
        _values(4.0, 2, ()),
        {"horizon_ticks": 4, "max_active": 2},
        {**_values(4, 2, ()), "note": 1},
        {**_values(4, 2, _REFERENCE), "work_units": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_continuous_batching(values)
    assert calls == []


def _values(horizon: object, max_active: object, requests: object) -> dict[str, object]:
    rows = [
        {"request_id": request_id, "arrival_tick": arrival, "output_tokens": length}
        for request_id, arrival, length in requests  # type: ignore[union-attr]
    ]
    return {"horizon_ticks": horizon, "max_active": max_active, "requests": rows}
