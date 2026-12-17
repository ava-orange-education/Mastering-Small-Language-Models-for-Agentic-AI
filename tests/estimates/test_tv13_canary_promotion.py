"""Independent fixtures for a simulated canary promotion."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import canary_promotion_simulation as canary
from utm_lab.estimates.canary_promotion_simulation import estimate_canary_promotion

_STAGES = (
    "validate_data",
    "test_code",
    "evaluate_model",
    "build_artifact",
    "validate_final_build",
    "authorize_canary",
    "deploy_canary",
    "verify_canary",
)
_BASE = "base-1"
_CAND = "cand-1"


def test_a_complete_match_promotes_and_a_ready_canary_failure_rolls_back() -> None:
    promoted = estimate_canary_promotion(_values(_rows(8)))
    assert promoted.decision == "simulated_promotion"
    assert promoted.decision_code == 1
    assert promoted.selected_build == _CAND
    assert promoted.blocking_stage == ""
    assert promoted.evaluated_stages == _STAGES
    missing = estimate_canary_promotion(_values(_rows(5)))
    assert missing.decision == "simulated_hold"
    assert missing.selected_build == ""
    assert missing.blocking_stage == "authorize_canary"
    assert missing.evaluated_stages == _STAGES[:5]
    early = estimate_canary_promotion(_values(_rows(3, failed="evaluate_model")))
    assert early.decision == "simulated_hold"
    assert early.blocking_stage == "evaluate_model"
    assert early.evaluated_stages == _STAGES[:3]
    assert early.selected_build == ""
    ready = estimate_canary_promotion(_values(_rows(8, failed="verify_canary"), ready=True))
    assert ready.decision == "simulated_rollback"
    assert ready.decision_code == 2
    assert ready.selected_build == _BASE
    assert ready.blocking_stage == "verify_canary"
    assert ready.evaluated_stages == _STAGES
    unready = estimate_canary_promotion(_values(_rows(8, failed="verify_canary"), ready=False))
    assert unready.decision == "simulated_hold"
    assert unready.selected_build == ""
    assert unready.blocking_stage == "verify_canary"
    assert unready.evaluated_stages == _STAGES


def test_mismatches_halt_and_later_rows_do_not_repair_an_earlier_block() -> None:
    final_build = estimate_canary_promotion(
        _values(_rows(8, build_at={"validate_final_build": "other-1"}))
    )
    assert final_build.decision == "simulated_hold"
    assert final_build.blocking_stage == "validate_final_build"
    assert final_build.evaluated_stages == _STAGES[:5]
    assert final_build.selected_build == ""
    verify = estimate_canary_promotion(
        _values(
            _rows(8, failed="verify_canary", build_at={"verify_canary": "other-1"}),
            ready=True,
        )
    )
    assert verify.decision == "simulated_hold"
    assert verify.selected_build == ""
    assert verify.blocking_stage == "verify_canary"
    assert verify.evaluated_stages == _STAGES
    later = estimate_canary_promotion(_values(_rows(8, failed="test_code")))
    assert later.decision == "simulated_hold"
    assert later.blocking_stage == "test_code"
    assert later.evaluated_stages == _STAGES[:2]
    empty = estimate_canary_promotion(_values([]))
    assert empty.decision == "simulated_hold"
    assert empty.evaluated_stages == ()
    assert empty.blocking_stage == "validate_data"
    assert empty.selected_build == ""


def test_malformed_prefixes_fail_before_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("canary simulation ran")

    monkeypatch.setattr(canary, "evaluate_canary_promotion", _blocked)
    skipped = [_row("validate_data"), _row("evaluate_model")]
    duplicate = [_row("validate_data"), _row("validate_data")]
    unknown = [_row("ship")]
    nine = [_row(stage) for stage in _STAGES] + [_row("validate_data")]
    rejected = (
        _values(skipped),
        _values(duplicate),
        _values(unknown),
        _values([{"stage": "validate_data", "build_id": _CAND, "passed": 1}]),
        _values([] , baseline=_CAND, candidate=_CAND),
        _values(_rows(1), candidate="c" * 17),
        _values(nine),
        {**_values(_rows(1)), "note": 1},
        {
            "baseline_id": _BASE,
            "candidate_id": _CAND,
            "baseline_rollback_ready": True,
        },
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_canary_promotion(values)
    assert calls == []


def _row(stage: str, passed: bool = True, build: str = _CAND) -> dict[str, object]:
    return {"stage": stage, "build_id": build, "passed": passed}


def _rows(
    count: int,
    failed: str = "",
    build_at: dict[str, str] | None = None,
) -> list[dict[str, object]]:
    overrides = {} if build_at is None else build_at
    return [
        _row(
            stage,
            passed=stage != failed,
            build=overrides.get(stage, _CAND),
        )
        for stage in _STAGES[:count]
    ]


def _values(
    rows: list[dict[str, object]],
    ready: bool = False,
    baseline: str = _BASE,
    candidate: str = _CAND,
) -> dict[str, object]:
    return {
        "baseline_id": baseline,
        "candidate_id": candidate,
        "baseline_rollback_ready": ready,
        "evidence": rows,
    }
