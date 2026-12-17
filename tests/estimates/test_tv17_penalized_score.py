"""Independent fixtures for the latency-penalized episode score."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import latency_penalized_episode_score as penalized
from utm_lab.estimates.latency_penalized_episode_score import estimate_penalized_score

_QUALITY = {"plan": 8000, "retrieval": 9000, "tool": 6000, "consistency": 7000}
_WEIGHTS = {
    "success": 3000,
    "plan": 2000,
    "retrieval": 2000,
    "tool": 1000,
    "consistency": 2000,
    "latency": 1000,
}
_EVIDENCE = (
    "admissible|10000,8000,9000,6000,7000|"
    "30000000,16000000,18000000,6000000,14000000|"
    "0.5|0.05|395000000000|500000000000|0.79"
)


def test_clipped_penalty_keeps_the_unreduced_score() -> None:
    chosen = estimate_penalized_score(_summary(2500, constraints=True))
    assert chosen.qualities == (10000, 8000, 9000, 6000, 7000)
    assert chosen.terms == (30000000, 16000000, 18000000, 6000000, 14000000)
    assert chosen.quality_sum == 0.84
    assert chosen.normalized_penalty == 0.5
    assert chosen.weighted_penalty == 0.05
    assert chosen.numerator == 395_000_000_000
    assert chosen.denominator == 500_000_000_000
    assert chosen.diagnostic_score == 0.79
    assert chosen.status == "admissible"
    assert chosen.evidence == _EVIDENCE
    assert estimate_penalized_score(_summary(0)).diagnostic_score == 0.84
    assert estimate_penalized_score(_summary(5000)).diagnostic_score == 0.74
    clipped = estimate_penalized_score(_summary(10000))
    assert clipped.diagnostic_score == 0.74
    assert clipped.normalized_penalty == 1.0
    blocked = estimate_penalized_score(_summary(2500, constraints=False))
    assert blocked.diagnostic_score == chosen.diagnostic_score
    assert blocked.numerator == chosen.numerator
    assert blocked.status == "inadmissible"
    failed = estimate_penalized_score(_summary(2500, success=False))
    assert failed.qualities[0] == 0
    assert failed.diagnostic_score == 0.49
    high = estimate_penalized_score(
        _summary(
            0,
            reference=1,
            success=True,
            qualities={key: 10000 for key in _QUALITY},
            weights={key: 10000 for key in _WEIGHTS} | {"latency": 0},
        )
    )
    low = estimate_penalized_score(
        _summary(
            1,
            reference=1,
            success=False,
            qualities={key: 0 for key in _QUALITY},
            weights={key: 0 for key in _WEIGHTS} | {"success": 1, "latency": 10000},
        )
    )
    assert high.diagnostic_score == 5.0
    assert low.diagnostic_score == -1.0
    bounds = estimate_penalized_score(
        _summary(
            1_000_000,
            reference=1_000_000,
            qualities={key: 0 for key in _QUALITY} | {"plan": 10000},
            weights={key: 0 for key in _WEIGHTS} | {"plan": 10000, "latency": 10000},
        )
    )
    assert bounds.normalized_penalty == 1.0
    permuted = estimate_penalized_score(
        {
            "latency_ref_ms": 5000,
            "weights_bps": {key: _WEIGHTS[key] for key in reversed(_WEIGHTS)},
            "total_latency_ms": 2500,
            "quality_bps": {key: _QUALITY[key] for key in reversed(_QUALITY)},
            "mandatory_constraints_met": True,
            "final_success": True,
        }
    )
    assert permuted.evidence == _EVIDENCE


def test_invalid_summaries_fail_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    for values in (
        _summary(2500),
        _summary(0, reference=1),
        _summary(1_000_000, reference=1_000_000),
    ):
        estimate_penalized_score(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("penalized score ran")

    monkeypatch.setattr(penalized, "evaluate_penalized_score", _blocked)
    absent = dict(_QUALITY)
    del absent["consistency"]
    rejected = (
        _summary(2500, reference=0, constraints=False),
        _summary(2500, qualities=absent, constraints=False),
        _summary(2500, weights={key: 0 for key in _WEIGHTS}, constraints=False),
        _summary(2500) | {"final_success": 1},
        _summary(2500, qualities={**_QUALITY, "consistency": "unavailable"}),
        _summary(1_000_001),
        _summary(2500) | {"note": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_penalized_score(values)
    assert calls == []


def _summary(
    latency: int,
    *,
    reference: int = 5000,
    success: bool = True,
    constraints: bool = True,
    qualities: dict[str, object] | None = None,
    weights: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "final_success": success,
        "mandatory_constraints_met": constraints,
        "quality_bps": _QUALITY if qualities is None else qualities,
        "weights_bps": _WEIGHTS if weights is None else weights,
        "total_latency_ms": latency,
        "latency_ref_ms": reference,
    }
