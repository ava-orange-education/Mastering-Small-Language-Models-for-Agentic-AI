"""Capability retention percentages, independent gates, and declared bounds."""

import copy
import math

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.capability_retention_gates import _descriptor as descriptor
from utm_lab.estimates.capability_retention_gates import (
    estimate_capability_retention as estimate,
)
from utm_lab.estimates.capability_retention_gates import (
    resolve_capability_retention as resolve,
)


def _fixture(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "base_scores": [80, 40, 0, -10, 0.5],
        "adapted_scores": [72, 48, 5, -12, 0.25],
        "tiny_threshold": 1,
        "base_target": 60,
        "adapted_target": 70,
        "minimum_target_gain": 10,
        "minimum_retention": 85,
        "required_behavior": True,
    }
    payload.update(overrides)
    return payload


def _scores(
    count: int,
    base: object = 1,
    adapted: object = 1,
    *,
    tiny: object = 1,
    behavior: object = True,
    minimum_retention: object = 0,
) -> dict[str, object]:
    return {
        "base_scores": [base] * count,
        "adapted_scores": [adapted] * count,
        "tiny_threshold": tiny,
        "base_target": 0,
        "adapted_target": 0,
        "minimum_target_gain": 0,
        "minimum_retention": minimum_retention,
        "required_behavior": behavior,
    }


def _close(left: float, right: float) -> None:
    assert math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def test_primary_fixture_passes_every_gate() -> None:
    result = estimate(_fixture())
    assert result.differences == (-8.0, 8.0, 5.0, -2.0, -0.25)
    assert result.retentions[0] is not None and result.retentions[1] is not None
    assert result.retentions[4] is not None
    _close(result.retentions[0], 90.0)
    _close(result.retentions[1], 120.0)
    assert result.retentions[2] is None and result.retention_reasons[2] == "nonpositive_baseline"
    assert result.retentions[3] is None and result.retention_reasons[3] == "nonpositive_baseline"
    _close(result.retentions[4], 50.0)
    assert result.eligible_count == 3
    assert result.mean_retention is not None
    _close(result.mean_retention, 260.0 / 3.0)
    assert result.tiny_baseline == (False, False, False, False, True)
    _close(result.target_gain, 10.0)
    assert result.target_gate is True
    assert result.retention_gate is True
    assert result.behavior_gate is True
    assert result.overall_pass is True


def test_each_gate_can_fail_while_the_others_pass() -> None:
    target = estimate(_fixture(adapted_target=69))
    assert target.target_gate is False
    assert target.retention_gate is True
    assert target.behavior_gate is True
    assert target.overall_pass is False
    retention = estimate(_fixture(adapted_scores=[40, 48, 5, -12, 0.25]))
    assert retention.target_gate is True
    assert retention.retention_gate is False
    assert retention.behavior_gate is True
    assert retention.overall_pass is False
    behavior = estimate(_fixture(required_behavior=False))
    assert behavior.target_gate is True
    assert behavior.retention_gate is True
    assert behavior.behavior_gate is False
    assert behavior.overall_pass is False


def test_inclusive_thresholds_unavailable_mean_and_signed_ratios() -> None:
    equal_target = estimate(_fixture())
    assert equal_target.target_gain == equal_target.minimum_target_gain
    assert equal_target.target_gate is True
    equal_mean = estimate(
        {
            "base_scores": [40, 40],
            "adapted_scores": [36, 44],
            "tiny_threshold": 1,
            "base_target": 60,
            "adapted_target": 70,
            "minimum_target_gain": 10,
            "minimum_retention": 100,
            "required_behavior": True,
        }
    )
    assert equal_mean.mean_retention == 100.0
    assert equal_mean.retention_gate is True
    assert equal_mean.overall_pass is True
    unavailable = estimate(
        _fixture(
            base_scores=[0, -10],
            adapted_scores=[5, -12],
        )
    )
    assert unavailable.eligible_count == 0
    assert unavailable.mean_retention is None
    assert unavailable.mean_reason == "no_eligible_retention"
    assert unavailable.retention_gate is False
    assert unavailable.target_gate is True
    assert unavailable.behavior_gate is True
    assert unavailable.overall_pass is False
    unflagged = estimate(_scores(1, base=1, adapted=2, tiny=1))
    assert unflagged.tiny_baseline == (False,)
    _close(unflagged.retentions[0], 200.0)  # type: ignore[arg-type]
    included = estimate(
        _fixture(
            base_scores=[0.5, 80],
            adapted_scores=[0.25, 80],
            minimum_retention=0,
        )
    )
    assert included.tiny_baseline == (True, False)
    assert included.eligible_count == 2
    assert included.mean_retention == 75.0
    signed = estimate(
        _fixture(
            base_scores=[10, 10],
            adapted_scores=[15, -5],
            minimum_retention=0,
        )
    )
    assert signed.retentions == (150.0, -50.0)
    assert signed.mean_retention == 50.0
    assert signed.tiny_baseline == (False, False)


def test_inputs_stay_immutable_for_mixed_numeric_forms() -> None:
    payload = _fixture()
    before = copy.deepcopy(payload)
    integers = estimate(payload)
    assert payload == before
    mixed = estimate(
        _fixture(
            base_scores=[80.0, 40, 0, -10.0, 0.5],
            adapted_scores=[72, 48.0, 5, -12, 0.25],
            tiny_threshold=1.0,
            base_target=60.0,
            minimum_target_gain=10.0,
            minimum_retention=85.0,
        )
    )
    assert integers.differences == mixed.differences
    assert integers.retentions == mixed.retentions
    assert integers.overall_pass is mixed.overall_pass


def test_invalid_requests_do_not_evaluate(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> tuple[object, ...]:
        raise AssertionError("evaluated")

    monkeypatch.setattr("utm_lab.estimates.capability_retention_gates._evaluate", fail)
    experiment = descriptor()
    resolved = resolve(experiment, _fixture())
    assert resolved["component_count"] == 5
    rejected = (
        (_fixture(base_scores=[]), "base_scores must be a nonempty sequence"),
        (_fixture(adapted_scores=[72, 48]), "component sequences are misaligned"),
        (_fixture(base_scores=[True, 40, 0, -10, 0.5]), "base_scores contains a non-number"),
        (_fixture(adapted_scores=["72", 48, 5, -12, 0.25]), "adapted_scores contains a non-number"),
        (_fixture(base_scores=None), "base_scores rejects explicit null"),
        (_fixture(tiny_threshold=math.nan), "tiny_threshold rejects nonfinite values"),
        (_fixture(tiny_threshold=0), "tiny_threshold must be positive"),
        (_fixture(tiny_threshold=-1), "tiny_threshold must be positive"),
        (_fixture(required_behavior=1), "required_behavior requires a bool"),
        (_fixture(required_behavior=None), "required_behavior rejects explicit null"),
        (_fixture(base_target=10**400), "base_target magnitude exceeds"),
        (_fixture(minimum_retention=101), "minimum_retention magnitude exceeds"),
        (_scores(9), "component count exceeds the declared bound"),
        (_scores(1, base=-85, adapted=85), "difference arithmetic exceeds the declared bound"),
        (_scores(1, base=1, adapted=11), "retention ratio exceeds the declared bound"),
        (_scores(5, base=1, adapted=10), "mean accumulation exceeds the declared bound"),
        (
            {
                **_scores(7, base=1, adapted=0),
                "base_scores": [1, 1, 1, 1, 1, 1, 1, 0],
                "adapted_scores": [0, 0, 0, 0, 0, 0, 0, 0],
            },
            "aggregate work exceeds the declared bound",
        ),
        (
            {
                **_scores(5),
                "base_scores": [1, 1, 1, 1, 1, 0, 0, 0],
                "adapted_scores": [1, 1, 1, 1, 1, 0, 0, 0],
            },
            "serialized retention exceeds the declared bound",
        ),
        (_fixture(component_count=1), "component_count does not match the supplied sequences"),
    )
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate(payload)


def test_accepted_arithmetic_and_output_boundaries() -> None:
    magnitude = estimate(_scores(1, base=100, adapted=100, tiny=100, minimum_retention=-100))
    assert magnitude.retentions == (100.0,)
    assert magnitude.tiny_baseline == (False,)
    wide = estimate(_scores(1, base=-80, adapted=80, minimum_retention=-85))
    assert wide.differences == (160.0,)
    assert wide.retentions == (None,)
    ratio = estimate(_scores(1, base=1, adapted=10, minimum_retention=0))
    assert ratio.retentions == (1000.0,)
    accumulated = estimate(_scores(4, base=1, adapted=10, minimum_retention=0))
    assert accumulated.mean_retention == 1000.0
    boundary = estimate(
        {
            **_scores(6, base=1, adapted=1),
            "base_scores": [1, 1, 1, 1, 1, 1, 0, 0],
            "adapted_scores": [1, 1, 1, 1, 1, 1, 0, 0],
        }
    )
    assert boundary.eligible_count == 6
    assert boundary.mean_retention == 100.0
    assert len(boundary.outputs) == 10
