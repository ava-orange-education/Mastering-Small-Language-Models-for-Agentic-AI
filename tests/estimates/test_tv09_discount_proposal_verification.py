"""Exact discount arithmetic, half-up rounding, and declared bounds."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.discount_proposal_verification import (
    _descriptor as descriptor,
)
from utm_lab.estimates.discount_proposal_verification import (
    estimate_discount_proposal as estimate,
)
from utm_lab.estimates.discount_proposal_verification import (
    resolve_discount_proposal as resolve,
)


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "base_cents": 15000,
        "discount_bps": 1500,
        "proposed_final_cents": 12750,
    }
    payload.update(overrides)
    return payload


def test_matching_and_low_proposals_for_the_fifteen_percent_fixture() -> None:
    matched = estimate(_request())
    assert matched.expected_final_cents == 12750
    assert matched.signed_difference == 0
    assert matched.matches is True
    assert matched.numerator == 127_500_000
    low = estimate(_request(proposed_final_cents=12749))
    assert low.expected_final_cents == 12750
    assert low.signed_difference == -1
    assert low.matches is False


def test_half_up_boundary_and_price_endpoints() -> None:
    half = estimate(_request(base_cents=1, discount_bps=5000, proposed_final_cents=1))
    assert half.expected_final_cents == 1
    assert half.signed_difference == 0
    assert half.matches is True
    preserved = estimate(_request(base_cents=100, discount_bps=0, proposed_final_cents=100))
    assert preserved.expected_final_cents == 100
    assert preserved.matches is True
    full = estimate(_request(base_cents=100, discount_bps=10000, proposed_final_cents=0))
    assert full.expected_final_cents == 0
    assert full.signed_difference == 0
    assert full.matches is True
    for discount in (0, 1500, 10000):
        zero = estimate(_request(base_cents=0, discount_bps=discount, proposed_final_cents=0))
        assert zero.expected_final_cents == 0
        assert zero.signed_difference == 0
        assert zero.matches is True
    below = estimate(_request(base_cents=1, discount_bps=7500, proposed_final_cents=0))
    assert below.expected_final_cents == 0
    assert below.numerator == 2500
    assert below.matches is True
    above = estimate(_request(base_cents=100, discount_bps=0, proposed_final_cents=101))
    assert above.expected_final_cents == 100
    assert above.signed_difference == 1
    assert above.matches is False


def test_requests_stay_immutable_across_independent_runs() -> None:
    payload = _request()
    first = estimate(payload)
    payload["proposed_final_cents"] = 0
    second = estimate(_request())
    assert first == second
    assert first.signed_difference == 0


def test_invalid_inputs_and_resource_boundaries() -> None:
    experiment = descriptor()
    admitted = resolve(experiment, _request())
    assert admitted["base_cents"] == 15000
    assert admitted["discount_bps"] == 1500
    boundary = estimate(
        _request(base_cents=15000, discount_bps=10000, proposed_final_cents=15000)
    )
    assert boundary.expected_final_cents == 0
    assert boundary.signed_difference == 15000
    assert boundary.matches is False
    proposed_edge = estimate(
        _request(base_cents=10000, discount_bps=0, proposed_final_cents=25000)
    )
    assert proposed_edge.signed_difference == 15000
    rejected = {
        "base amount exceeds the declared bound": _request(base_cents=15001),
        "proposed amount exceeds the declared bound": _request(proposed_final_cents=25001),
        "discount is outside the declared range": _request(discount_bps=10001),
        "intermediate arithmetic exceeds the declared bound": _request(discount_bps=1499),
        "signed difference exceeds the declared bound": _request(
            base_cents=0,
            discount_bps=0,
            proposed_final_cents=15001,
        ),
        "serialized discount output exceeds the declared bound": _request(
            proposed_final_cents=25000
        ),
        "base_cents requires an int": _request(base_cents=True),
        "base_cents rejects explicit null": _request(base_cents=None),
        "base_cents rejects a negative value": _request(base_cents=-1),
        "discount_bps requires an int": _request(discount_bps=1500.0),
        "discount_bps rejects explicit null": _request(discount_bps=None),
        "proposed_final_cents requires an int": _request(proposed_final_cents="12750"),
        "proposed_final_cents rejects a negative value": _request(proposed_final_cents=-1),
        "request contains an unknown parameter": _request(extra=1),
    }
    with pytest.raises(ContractViolation, match="discount is outside the declared range"):
        resolve(experiment, _request(discount_bps=-1))
    with pytest.raises(ContractViolation, match="base amount exceeds the declared bound"):
        resolve(experiment, _request(base_cents=10**400))
    with pytest.raises(ContractViolation, match="proposed_final_cents requires an int"):
        resolve(experiment, _request(proposed_final_cents=12750.0))
    for message, payload in rejected.items():
        with pytest.raises(ContractViolation, match=message):
            resolve(experiment, payload)
