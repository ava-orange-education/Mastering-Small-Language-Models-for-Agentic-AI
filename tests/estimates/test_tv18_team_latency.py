"""Independent fixtures for the team latency proxy."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import team_latency_proxy as latency
from utm_lab.estimates.team_latency_proxy import estimate_team_latency

_AGENTS = (("a", 120), ("b", 70), ("c", 90))
_EDGES = (("a", "b", 20), ("b", "c", 15), ("a", "c", 10))
_EVIDENCE = "3|3|120|a|45|165|a:120;b:70;c:90|a,b:20;b,c:15;a,c:10"


def test_proxy_keeps_declaration_order_and_directed_pairs() -> None:
    chosen = estimate_team_latency(_request(_AGENTS, _EDGES))
    assert chosen.tied_ids == ("a",)
    assert chosen.max_processing_ms == 120
    assert chosen.communication_sum_ms == 45
    assert chosen.team_latency_ms == 165
    assert chosen.evidence == _EVIDENCE
    permuted = estimate_team_latency(_request(_AGENTS, (("a", "c", 10), ("a", "b", 20), ("b", "c", 15))))
    assert permuted.team_latency_ms == chosen.team_latency_ms
    assert permuted.max_processing_ms == chosen.max_processing_ms
    assert permuted.communication_sum_ms == chosen.communication_sum_ms
    assert permuted.evidence.endswith("|a,c:10;a,b:20;b,c:15")
    alone = estimate_team_latency(_request((("a", 120),), ()))
    assert alone.communication_sum_ms == 0
    assert alone.team_latency_ms == 120
    assert alone.evidence == "1|0|120|a|0|120|a:120|"
    zeros = estimate_team_latency(_request((("a", 0), ("b", 0)), ()))
    assert zeros.tied_ids == ("a", "b")
    assert zeros.team_latency_ms == 0
    tied = estimate_team_latency(_request((("c", 120), ("a", 120), ("b", 70)), ()))
    assert tied.tied_ids == ("c", "a")
    opposite = estimate_team_latency(
        _request((("a", 120), ("b", 70)), (("a", "b", 20), ("b", "a", 15)))
    )
    assert opposite.communication_sum_ms == 35
    assert opposite.team_latency_ms == 155
    agents = tuple((f"a{index}", 0) for index in range(8))
    edges = tuple(("a0", f"a{index}", 1_000_000) for index in range(1, 8))
    edges += tuple((f"a{index}", "a0", 1_000_000) for index in range(1, 8))
    edges += (("a1", "a2", 1_000_000), ("a2", "a1", 1_000_000))
    wide = estimate_team_latency(_request((("a0", 1_000_000), *agents[1:]), edges))
    assert wide.agent_ids[0] == "a0"
    assert len(wide.edges) == 16
    assert wide.max_processing_ms == 1_000_000
    assert wide.communication_sum_ms == 16_000_000
    assert wide.team_latency_ms == 17_000_000


def test_invalid_accounts_fail_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    for values in (
        _request(_AGENTS, _EDGES),
        _request((("a" * 16, 0),), ()),
        _request((("a", 1_000_000), ("b", 0)), (("a", "b", 0), ("b", "a", 1_000_000))),
    ):
        estimate_team_latency(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("team latency ran")

    monkeypatch.setattr(latency, "evaluate_team_latency", _blocked)
    rejected = (
        _request((("a", 120), ("a", 1)), ()),
        _request(_AGENTS, (("a", "a", 1),)),
        _request(_AGENTS, (("a", "z", 1),)),
        _request(_AGENTS, (("a", "b", 20), ("a", "b", 5))),
        _request((("a.b", 1),), ()),
        _request(_AGENTS, (("a", "b", True),)),
        _request(_AGENTS, (("a", "b", 1_000_001),)),
        _request(tuple((f"a{index}", 0) for index in range(9)), ()),
        _request(
            tuple((f"a{index}", 0) for index in range(8)),
            tuple(("a0", f"a{(index % 7) + 1}", 0) for index in range(17)),
        ),
        {**_request(_AGENTS, _EDGES), "note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_team_latency(values)
    assert calls == []


def _request(
    agents: tuple[tuple[object, object], ...],
    edges: tuple[tuple[object, object, object], ...],
) -> dict[str, object]:
    return {
        "agents": [
            {"agent_id": agent, "processing_ms": duration} for agent, duration in agents
        ],
        "communications": [
            {"sender_id": sender, "receiver_id": receiver, "communication_ms": duration}
            for sender, receiver, duration in edges
        ],
    }
