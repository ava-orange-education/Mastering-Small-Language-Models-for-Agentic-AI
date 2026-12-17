"""Independent fixtures for constrained route selection."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import constrained_route_selection as routes
from utm_lab.estimates.constrained_route_selection import estimate_route_selection

_GENERALIST = ("generalist", 8400, 90, 512, 18000, 70, True, True)
_EXPERT = ("expert", 9200, 160, 400, 15000, 60, True, True)
_EVIDENCE = (
    "selected|1|generalist|8400|1|120,512,18000,70|"
    "generalist:8400:90,512,18000,70:1:1:;"
    "expert:9200:160,400,15000,60:1:1:latency_exceeded"
)
_ALL = (
    "unavailable",
    "locality_required",
    "latency_exceeded",
    "memory_exceeded",
    "peak_power_exceeded",
    "thermal_load_exceeded",
)


def test_generalist_selection_and_independent_failures() -> None:
    chosen = estimate_route_selection(_request((_GENERALIST, _EXPERT), local=True))
    assert chosen.status == "selected"
    assert chosen.feasible_count == 1
    assert chosen.selected_id == "generalist"
    assert chosen.selected_quality == 8400
    assert chosen.reason_rows == ((), ("latency_exceeded",))
    assert chosen.evidence == _EVIDENCE
    memory = _only("memory", memory=513)
    power = _only("power", power=18001)
    thermal = _only("thermal", thermal=71)
    assert estimate_route_selection(_request((memory,))).reason_rows == (("memory_exceeded",),)
    assert estimate_route_selection(_request((power,))).reason_rows == (("peak_power_exceeded",),)
    assert estimate_route_selection(_request((thermal,))).reason_rows == (
        ("thermal_load_exceeded",),
    )
    blocked = (
        "blocked",
        9900,
        121,
        513,
        18001,
        71,
        False,
        False,
    )
    assert estimate_route_selection(_request((blocked,), local=True)).reason_rows == (_ALL,)
    unavailable = _only("down", available=False)
    remote = ("remote", 9200, 90, 400, 15000, 60, True, False)
    assert estimate_route_selection(_request((unavailable,))).reason_rows == (("unavailable",),)
    assert estimate_route_selection(_request((remote,), local=True)).reason_rows == (
        ("locality_required",),
    )
    tied = estimate_route_selection(
        _request((_GENERALIST, ("later", 8400, 90, 512, 18000, 70, True, True)))
    )
    assert tied.selected_id == "generalist"
    assert tied.feasible_count == 2
    exact = estimate_route_selection(_request((("edge", 1, 0, 0, 0, 0, True, True),), latency=0, memory=0, power=0, thermal=0))
    assert exact.selected_id == "edge"
    none = estimate_route_selection(_request((("a", 1, 1, 0, 0, 0, True, True),), latency=0, memory=0, power=0, thermal=0))
    assert none.status == "no_feasible_route"
    assert none.selected_id is None
    assert none.selected_quality is None
    open_remote = estimate_route_selection(_request((remote, _GENERALIST), local=False))
    assert open_remote.selected_id == "remote"
    assert open_remote.selected_quality == 9200
    assert open_remote.reason_rows == ((), ())


def test_invalid_routes_fail_before_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    for values in (
        _request((_GENERALIST, _EXPERT)),
        _request((("a" * 16, 0, 0, 0, 0, 0, True, True),), latency=0, memory=0, power=0, thermal=0),
        _request(tuple(_only(f"r{index}") for index in range(8))),
    ):
        estimate_route_selection(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("route selection ran")

    monkeypatch.setattr(routes, "evaluate_route_selection", _blocked)
    malformed = _request((_GENERALIST, ("bad", 1, 1, 1, 1, 1, "false", False)))
    rejected = (
        malformed,
        _request((("a.b", 1, 1, 1, 1, 1, True, True),)),
        _request((("a", 10001, 1, 1, 1, 1, True, True),)),
        _request((_GENERALIST,), thermal=101),
        _request(tuple(_only(f"r{index}") for index in range(9))),
        _request((_GENERALIST, _GENERALIST)),
        {**_request((_GENERALIST,)), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_route_selection(values)
    assert calls == []


def _only(
    route_id: str,
    *,
    memory: int = 512,
    power: int = 18000,
    thermal: int = 70,
    available: bool = True,
) -> tuple[object, ...]:
    return (route_id, 1000, 90, memory, power, thermal, available, True)


def _request(
    rows: tuple[tuple[object, ...], ...],
    *,
    latency: int = 120,
    memory: int = 512,
    power: int = 18000,
    thermal: int = 70,
    local: bool = True,
) -> dict[str, object]:
    return {
        "max_latency_ms": latency,
        "max_memory_mib": memory,
        "max_peak_power_mw": power,
        "max_thermal_load_units": thermal,
        "require_local": local,
        "candidates": [
            {
                "route_id": row[0],
                "quality_bps": row[1],
                "latency_ms": row[2],
                "memory_mib": row[3],
                "peak_power_mw": row[4],
                "thermal_load_units": row[5],
                "available": row[6],
                "is_local": row[7],
            }
            for row in rows
        ],
    }
