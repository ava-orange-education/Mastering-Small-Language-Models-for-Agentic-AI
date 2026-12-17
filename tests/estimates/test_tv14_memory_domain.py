"""Independent fixtures for synthetic host and device capacity."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import memory_domain_capacity as memory
from utm_lab.estimates.memory_domain_capacity import estimate_memory_domain


def test_device_kv_sets_the_limit_until_the_host_budget_is_tighter() -> None:
    device_only = estimate_memory_domain(_values(_host(), _device()))
    assert device_only.decision == "base_feasible"
    assert device_only.sequence_limit == 22
    assert device_only.limiting_domains == ("device",)
    assert device_only.host_fixed_mib == 0
    assert device_only.host_headroom_mib == 4096
    assert device_only.host_sequence_limit is None
    assert device_only.device_fixed_mib == 3072
    assert device_only.device_headroom_mib == 5120
    assert device_only.device_sequence_limit == 22
    assert device_only.device_residual_mib == 192
    assert device_only.host_residual_mib == 4096
    shared = estimate_memory_domain(_values(_host(2048, 512, 256, 128, 64, 64, 128), _device()))
    assert shared.sequence_limit == 8
    assert shared.limiting_domains == ("host",)
    assert shared.host_fixed_mib == 1024
    assert shared.host_headroom_mib == 1024
    assert shared.host_residual_mib == 0
    assert shared.device_sequence_limit == 22
    assert shared.device_residual_mib == 3328
    blocked = estimate_memory_domain(_values(_host(1023, 512, 256, 128, 64, 64, 128), _device()))
    assert blocked.decision == "base_infeasible"
    assert blocked.sequence_limit is None
    assert blocked.affected_domains == ("host",)
    assert blocked.limiting_domains == ()
    assert blocked.host_headroom_mib == -1
    assert blocked.device_headroom_mib == 5120
    assert blocked.device_sequence_limit == 22
    assert blocked.host_residual_mib is None and blocked.device_residual_mib is None


def test_exact_fit_zero_and_tied_domains_are_finite_limits() -> None:
    exact = estimate_memory_domain(_values(_host(), _device(3072)))
    assert exact.decision == "base_feasible"
    assert exact.device_headroom_mib == 0
    assert exact.sequence_limit == 0
    assert exact.device_residual_mib == 0
    assert exact.limiting_domains == ("device",)
    tied = estimate_memory_domain(
        _values(_host(256, kv=128), _device(256, kv=128, weights=0, activations=0, runtime=0, buffers=0, safety=0))
    )
    assert tied.sequence_limit == 2
    assert tied.limiting_domains == ("host", "device")
    assert tied.host_residual_mib == 0 and tied.device_residual_mib == 0
    assert tied.evidence == "base_feasible|2|host,device|0,256,2|0,256,2|0,0"


def test_malformed_domains_fail_before_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _values(_host(), _device()),
        _values(_host(0), _device(0, kv=1, weights=0, activations=0, runtime=0, buffers=0, safety=0)),
        _values(
            _host(0),
            _device(1_000_000, kv=1_000_000, weights=0, activations=0, runtime=0, buffers=0, safety=0),
        ),
    )
    for values in admitted:
        estimate_memory_domain(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("memory accounting ran")

    monkeypatch.setattr(memory, "evaluate_memory_domain", _blocked)
    zero_kv = _host()
    zero_device = _device(kv=0, weights=0, activations=0, runtime=0, buffers=0, safety=0)
    rejected = (
        _values(zero_kv, zero_device),
        _values(_host(), _device(available=1_000_001)),
        _values(_host(available=-1), _device()),
        _values(_host(kv=True), _device()),
        _values(_host(available=4096.0), _device()),
        _values({key: value for key, value in _host().items() if key != "safety_mib"}, _device()),
        _values({**_host(), "note": 1}, _device()),
        {"host": _host()},
        {**_values(_host(), _device()), "note": 1},
        {**_values(_host(), _device()), "kv_span_mib": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_memory_domain(values)
    assert calls == []


def _host(
    available: object = 4096,
    weights: object = 0,
    activations: object = 0,
    runtime: object = 0,
    buffers: object = 0,
    safety: object = 0,
    kv: object = 0,
) -> dict[str, object]:
    return {
        "available_mib": available,
        "weights_mib": weights,
        "activations_mib": activations,
        "runtime_mib": runtime,
        "buffers_mib": buffers,
        "safety_mib": safety,
        "kv_per_sequence_mib": kv,
    }


def _device(
    available: object = 8192,
    kv: object = 224,
    weights: object = 2048,
    activations: object = 512,
    runtime: object = 256,
    buffers: object = 128,
    safety: object = 128,
) -> dict[str, object]:
    return {
        "available_mib": available,
        "weights_mib": weights,
        "activations_mib": activations,
        "runtime_mib": runtime,
        "buffers_mib": buffers,
        "safety_mib": safety,
        "kv_per_sequence_mib": kv,
    }


def _values(host: dict[str, object], device: dict[str, object]) -> dict[str, object]:
    return {"host": host, "device": device}
