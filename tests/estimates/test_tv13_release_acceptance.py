"""Independent fixtures for a synthetic release-acceptance gate."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import release_acceptance_gate as acceptance
from utm_lab.estimates.release_acceptance_gate import estimate_release_acceptance

_EQUAL = (9000, 120, 512, 9900, 200)
_PASS = ("pass", "pass", "pass", "pass", "pass", "pass")


def test_exact_thresholds_are_eligible_and_single_gates_block() -> None:
    eligible = estimate_release_acceptance(_values(_EQUAL))
    assert eligible.gates == _PASS
    assert eligible.failed_ids == ()
    assert eligible.failed_count == 0
    assert eligible.decision == "eligible_for_review"
    assert eligible.decision_code == 1
    assert eligible.evidence.endswith("|")
    latency = estimate_release_acceptance(_values((9500, 128, 512, 9900, 200)))
    assert latency.decision == "blocked"
    assert latency.failed_ids == ("latency",)
    assert latency.gates[1] == "fail"
    assert latency.failed_count == 1
    cost = estimate_release_acceptance(_values((9000, 120, 512, 9900, 201)))
    assert cost.failed_ids == ("cost",)
    policy = estimate_release_acceptance(_values(_EQUAL, policy=False))
    assert policy.failed_ids == ("policy",)
    assert policy.decision_code == 2
    quality = estimate_release_acceptance(_values((8999, 120, 512, 9900, 200)))
    memory = estimate_release_acceptance(_values((9000, 120, 513, 9900, 200)))
    reliability = estimate_release_acceptance(_values((9000, 120, 512, 9899, 200)))
    assert quality.failed_ids == ("quality",)
    assert memory.failed_ids == ("memory",)
    assert reliability.failed_ids == ("reliability",)


def test_simultaneous_failures_keep_the_fixed_gate_order() -> None:
    blocked = estimate_release_acceptance(
        _values((8999, 121, 513, 9899, 201), policy=False)
    )
    assert blocked.decision == "blocked"
    assert blocked.failed_ids == (
        "quality",
        "latency",
        "memory",
        "reliability",
        "cost",
        "policy",
    )
    assert blocked.failed_count == 6
    assert blocked.gates == ("fail",) * 6


def test_zero_and_ceiling_values_are_admitted() -> None:
    zeros = estimate_release_acceptance(_values((0, 0, 0, 0, 0), (0, 0, 0, 0, 0)))
    assert zeros.decision == "eligible_for_review"
    ceiling = (10_000, 1_000_000, 1_000_000, 10_000, 1_000_000)
    maximum = estimate_release_acceptance(_values(ceiling, ceiling))
    assert maximum.decision == "eligible_for_review"
    assert maximum.failed_count == 0


def test_malformed_candidates_fail_before_the_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("acceptance ran")

    monkeypatch.setattr(acceptance, "evaluate_release_acceptance", _blocked)
    missing = _values(_EQUAL)
    del missing["cost_micro"]
    rejected = (
        missing,
        {**_values(_EQUAL), "note": 1},
        _values((-1, 120, 512, 9900, 200)),
        _values((10_001, 120, 512, 9900, 200)),
        _values((9000, 1_000_001, 512, 9900, 200)),
        _values((9000.0, 120, 512, 9900, 200)),
        _values((True, 120, 512, 9900, 200)),
        _values(_EQUAL, policy=1),
        _values(_EQUAL, policy=None),
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_release_acceptance(values)
    assert calls == []


def _values(
    measured: tuple[object, ...],
    limits: tuple[object, ...] | None = None,
    policy: object = True,
) -> dict[str, object]:
    bounds = _EQUAL if limits is None else limits
    measured_keys = (
        "quality_bps",
        "latency_ms",
        "memory_mib",
        "reliability_bps",
        "cost_micro",
    )
    limit_keys = (
        "minimum_quality_bps",
        "maximum_latency_ms",
        "maximum_memory_mib",
        "minimum_reliability_bps",
        "maximum_cost_micro",
    )
    values: dict[str, object] = {}
    values.update(zip(measured_keys, measured, strict=True))
    values.update(zip(limit_keys, bounds, strict=True))
    values["policy_passed"] = policy
    return values
