"""Independent fixtures for synthetic gateway route admission."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import gateway_route_admission as routing
from utm_lab.estimates.gateway_route_admission import estimate_gateway_route

_BANNED = ("a-fast", "a-green", "a-v2", "b-low")


def _run(**overrides: object) -> object:
    values: dict[str, object] = {
        "caller_scope": "tenant-a",
        "correlation_id": "corr-1",
        "tenant_id": "tenant-a",
        "route_name": "summarize",
        "model_version": "v1",
        "input_text": "hello",
    }
    values.update(overrides)
    return estimate_gateway_route(values)


def test_declared_routes_select_the_least_loaded_endpoint() -> None:
    primary = _run()
    assert primary.decision == "routed"
    assert primary.eligible_count == 2
    assert primary.selected_id == "a-blue"
    version = _run(model_version="v2")
    assert version.decision == "routed"
    assert version.eligible_count == 1
    assert version.selected_id == "a-v2"
    denied = _run(tenant_id="tenant-b")
    assert denied.decision == "policy_denied"
    assert denied.eligible_count == 0
    assert denied.selected_id is None
    other = _run(caller_scope="tenant-b", tenant_id="tenant-b")
    assert other.decision == "routed"
    assert other.eligible_count == 1
    assert other.selected_id == "b-low"
    missing = _run(model_version="v3")
    assert missing.decision == "no_eligible_endpoint"
    assert missing.eligible_count == 0
    assert missing.selected_id is None
    trimmed = _run(
        caller_scope=" tenant-a ",
        correlation_id=" corr_1 ",
        tenant_id=" tenant-a ",
        route_name=" summarize ",
        model_version=" v1 ",
        input_text=" hello ",
        context_blob=" note ",
    )
    assert trimmed.caller_scope == "tenant-a"
    assert trimmed.correlation_id == "corr_1"
    assert trimmed.context_blob == "note"
    assert trimmed.selected_id == "a-blue"
    absent = _run(context_blob=None)
    assert absent.context_blob is None
    assert absent.selected_id == "a-blue"
    wide = _run(correlation_id="c" * 16, input_text="h" * 32, context_blob="x" * 32)
    assert wide.input_length == 32
    assert wide.selected_id == "a-blue"
    evidence = " ".join(
        str(item)
        for item in (primary.selected_id, primary.decision, *(output.output_id for output in primary.outputs))
    )
    assert "a-blue" in evidence
    assert all(endpoint_id not in evidence for endpoint_id in _BANNED)


def test_period_is_in_the_identifier_alphabet_and_slash_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routed = _run(correlation_id=" req.1 ")
    assert routed.correlation_id == "req.1"
    assert routed.decision == "routed"
    assert routed.eligible_count == 2
    assert routed.selected_id == "a-blue"
    tenant = _run(caller_scope="tenant.a", tenant_id=" tenant.a ")
    assert tenant.tenant_id == "tenant.a"
    assert tenant.decision == "no_eligible_endpoint"
    route = _run(route_name="sum.marize")
    assert route.route_name == "sum.marize"
    assert route.decision == "no_eligible_endpoint"
    version = _run(model_version="v.1")
    assert version.model_version == "v.1"
    assert version.decision == "no_eligible_endpoint"
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("admission ran")

    monkeypatch.setattr(routing, "evaluate_gateway_route", _blocked)
    monkeypatch.setattr(routing, "admit_route", _blocked)
    for key in ("correlation_id", "tenant_id", "route_name", "model_version"):
        with pytest.raises(ContractViolation, match="ASCII identifier alphabet"):
            _run(**{key: "a/b"})
    assert calls == []


def test_malformed_envelopes_fail_before_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("admission ran")

    monkeypatch.setattr(routing, "evaluate_gateway_route", _blocked)
    monkeypatch.setattr(routing, "admit_route", _blocked)
    rejected = (
        {**_base(), "tenant_id": "tenant a"},
        {**_base(), "route_name": "summarize/v1"},
        {**_base(), "model_version": "v1\u00e9"},
        {**_base(), "caller_scope": ""},
        {**_base(), "input_text": "   "},
        {**_base(), "input_text": "h" * 33},
        {**_base(), "correlation_id": "c" * 17},
        {**_base(), "context_blob": "   "},
        {**_base(), "context_blob": 1},
        {**_base(), "tenant_id": None},
        {**_base(), "tenant_id": True},
        {**_base(), "extra": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_gateway_route(values)
    with pytest.raises(ContractViolation):
        estimate_gateway_route({key: value for key, value in _base().items() if key != "input_text"})
    assert calls == []


def _base() -> dict[str, object]:
    return {
        "caller_scope": "tenant-a",
        "correlation_id": "corr-1",
        "tenant_id": "tenant-a",
        "route_name": "summarize",
        "model_version": "v1",
        "input_text": "hello",
    }
