"""Independent episode-latency fixtures. Expected values are not estimator calls."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.episode_latency import estimate_episode_latency


def _episode(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "repeat_counts": [1],
        "inference_ms": [0.0],
        "tool_use_ms": [0.0],
        "retrieval_ms": [0.0],
        "other_ms": [0.0],
    }
    values.update(overrides)
    return values


def test_tv03_inference_calls_are_cumulative_milliseconds() -> None:
    estimate = estimate_episode_latency(
        _episode(repeat_counts=[100], inference_ms=[200.0])
    )
    assert estimate.cumulative_inference_ms == 20_000.0
    assert estimate.episode_latency_ms == 20_000.0
    assert estimate.cumulative_tool_ms == 0.0
    assert estimate.cumulative_retrieval_ms == 0.0
    assert estimate.cumulative_other_ms == 0.0
    assert estimate.outputs[0].scalar is not None
    assert estimate.outputs[0].scalar.unit == "ms"
    assert estimate.outputs[-1].output_id == "episode_latency_ms"
    assert "do not overlap" in " ".join(estimate.assumptions)


def test_tv03_inference_and_tool_time_stay_separate() -> None:
    estimate = estimate_episode_latency(
        _episode(repeat_counts=[80], inference_ms=[150.0], tool_use_ms=[50.0])
    )
    assert estimate.cumulative_inference_ms == 12_000.0
    assert estimate.cumulative_tool_ms == 4_000.0
    assert estimate.cumulative_retrieval_ms == 0.0
    assert estimate.cumulative_other_ms == 0.0
    assert estimate.episode_latency_ms == 16_000.0


def test_tv03_fractional_zero_and_zero_repeat_groups() -> None:
    estimate = estimate_episode_latency(
        _episode(
            repeat_counts=[4, 1, 0],
            inference_ms=[10.0, 0.0, 200.0],
            tool_use_ms=[0.0, 0.0, 50.0],
            retrieval_ms=[2.5, 0.0, 50.0],
            other_ms=[0.5, 2.5, 50.0],
        )
    )
    assert estimate.cumulative_inference_ms == 40.0
    assert estimate.cumulative_tool_ms == 0.0
    assert estimate.cumulative_retrieval_ms == 10.0
    assert estimate.cumulative_other_ms == 4.5
    assert estimate.episode_latency_ms == 54.5
    assert estimate.cumulative_other_ms != int(estimate.cumulative_other_ms)


@pytest.mark.parametrize(
    "overrides",
    [
        {"inference_ms": [True]},
        {"inference_ms": ["200"]},
        {"inference_ms": [None]},
        {"inference_ms": [200]},
        {"inference_ms": [-1.0]},
        {"inference_ms": [float("nan")]},
        {"inference_ms": [float("inf")]},
        {"repeat_counts": [100.0]},
        {"repeat_counts": [-1]},
        {"repeat_counts": [True]},
        {"repeat_counts": [10**9 + 1]},
        {"network_ms": [1.0]},
        {"repeat_counts": []},
        {"repeat_counts": [1, 1], "inference_ms": [1.0]},
        {"repeat_counts": [1] * 33, "inference_ms": [0.0] * 33, "tool_use_ms": [0.0] * 33, "retrieval_ms": [0.0] * 33, "other_ms": [0.0] * 33},
    ],
)
def test_tv03_latency_rejects_invalid_inputs(overrides: dict[str, object]) -> None:
    with pytest.raises(ContractViolation) as caught:
        estimate_episode_latency(_episode(**overrides))
    assert caught.value.code == "INVALID_PARAMETER"


def test_tv03_latency_rejects_nonfinite_and_over_total_arithmetic() -> None:
    with pytest.raises(ContractViolation, match="supported domain") as overflow:
        estimate_episode_latency(_episode(repeat_counts=[2], inference_ms=[1e308]))
    assert overflow.value.code == "INVALID_PARAMETER"
    with pytest.raises(ContractViolation, match="declared total") as bounded:
        estimate_episode_latency(
            _episode(
                repeat_counts=[10**9, 10**9],
                inference_ms=[1e6, 1e6],
                tool_use_ms=[0.0, 0.0],
                retrieval_ms=[0.0, 0.0],
                other_ms=[0.0, 0.0],
            )
        )
    assert bounded.value.code == "INVALID_PARAMETER"
