"""Independent fixtures for half-open windowed token throughput."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import windowed_token_throughput as throughput
from utm_lab.estimates.windowed_token_throughput import estimate_windowed_throughput

_WIDE = (
    ("A", (0, 500, 1000, 1500, 2000, 2500)),
    ("B", (50, 350, 650, 950, 1250, 1550, 1850, 2150, 2450)),
)
_EDGES = (
    ("A", (99, 100, 150, 200, 201)),
    ("B", (100, 100, 199)),
)


def test_reference_windows_count_the_half_open_interval() -> None:
    wide = estimate_windowed_throughput(_values(0, 3000, _WIDE))
    assert wide.duration_ms == 3000
    assert wide.counts == (6, 9)
    assert wide.token_count == 15
    assert wide.tokens_per_second == 5.0
    assert wide.evidence == "3000|15|5.0|A:6,B:9"
    edges = estimate_windowed_throughput(_values(100, 200, _EDGES))
    assert edges.duration_ms == 100
    assert edges.counts == (2, 3)
    assert edges.token_count == 5
    assert edges.tokens_per_second == 50.0
    assert edges.evidence == "100|5|50.0|A:2,B:3"
    idle = estimate_windowed_throughput(_values(0, 3000, (*_WIDE, ("C", ()))))
    assert idle.counts == (6, 9, 0)
    assert idle.token_count == 15
    assert idle.tokens_per_second == 5.0


def test_empty_and_out_of_window_inputs_have_a_zero_rate() -> None:
    empty = estimate_windowed_throughput(_values(0, 3000, ()))
    assert empty.duration_ms == 3000
    assert empty.counts == ()
    assert empty.token_count == 0
    assert empty.tokens_per_second == 0.0
    outside = estimate_windowed_throughput(_values(100, 200, (("A", (200, 201)), ("B", ()))))
    assert outside.counts == (0, 0)
    assert outside.token_count == 0
    assert outside.tokens_per_second == 0.0


def test_malformed_windows_fail_before_counting(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _values(0, 1_000_000, ()),
        _values(0, 1, tuple((f"r{index}", ()) for index in range(8))),
        _values(0, 1, (("A", (0,) * 16), ("B", (0,) * 16))),
    )
    for values in admitted:
        estimate_windowed_throughput(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("throughput count ran")

    monkeypatch.setattr(throughput, "evaluate_windowed_throughput", _blocked)
    rejected = (
        _values(100, 100, ()),
        _values(200, 100, ()),
        _values(0, 3000, (("A", (0,)), ("A", (1,)))),
        _values(0, 3000, (("A", (True,)),)),
        _values(100.0, 200, ()),
        _values(0, 3000, (("A", (150, 100)),)),
        _values(0, 8, tuple((f"r{index}", ()) for index in range(9))),
        _values(0, 20, (("A", tuple(range(17))),)),
        _values(0, 1, (("A", (0,) * 16), ("B", (0,) * 16), ("C", (0,)))),
        _values(0, 1, (("A", (-1,)),)),
        _values(0, 1, (("A", (1_000_001,)),)),
        _values(0, 1, (("A" * 17, ()),)),
        {"window_start_ms": 0, "window_end_ms": 1},
        {**_values(0, 1, ()), "note": 1},
        {**_values(0, 3000, _WIDE), "request_count": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_windowed_throughput(values)
    assert calls == []


def _values(start: object, end: object, requests: object) -> dict[str, object]:
    rows = [
        {"request_id": request_id, "emissions": list(emissions)}
        for request_id, emissions in requests  # type: ignore[union-attr]
    ]
    return {"window_start_ms": start, "window_end_ms": end, "requests": rows}
