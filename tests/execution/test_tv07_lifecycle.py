"""TV07 — lifecycle, leases, cancellation, deadline, and controlled failure."""

import threading

import pytest

from tests.fixtures.mode_a import EchoHandler, check, request, world
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.ports import ProgressEvent
from utm_lab.execution.transitions import ensure_transition


def _states(snapshot: object) -> list[str]:
    return [event.state for event in snapshot.events]  # type: ignore[attr-defined]


def test_tv07_success_and_failure_follow_legal_transitions() -> None:
    coordinator, _handler, runtime, _clock = world()
    success = coordinator.submit("session-a", request())
    assert _states(success) == ["requested", "validating", "ready", "running", "succeeded"]
    assert runtime.release_count == 1
    assert runtime.acquire_count == 1
    assert runtime.quarantine_count == 0
    failing = EchoHandler()
    failing.explode = True
    failed_coordinator, failed_handler, failed_runtime, _clock = world(handler=failing)
    failed = failed_coordinator.submit("session-a", request())
    assert failed.state == "failed"
    assert failed.diagnostic is not None
    assert failed.diagnostic.code == "INTERNAL_ERROR"
    assert "resources/" not in failed.diagnostic.message
    assert failed_handler.calls == 1
    assert failed_runtime.cleanup_count == 1
    assert failed_runtime.release_count == 1
    assert "succeeded" not in _states(failed)


def test_tv07_illegal_and_repeated_terminal_transitions_are_rejected() -> None:
    ensure_transition("running", "succeeded")
    ensure_transition("running", "cancelling")
    ensure_transition("cancelling", "cancelled")
    ensure_transition("cancelling", "failed")
    with pytest.raises(ContractViolation, match="illegal"):
        ensure_transition("succeeded", "running")
    with pytest.raises(ContractViolation, match="illegal"):
        ensure_transition("succeeded", "failed")
    coordinator, _handler, _runtime, _clock = world()
    snapshot = coordinator.submit("session-a", request())
    assert [event.state for event in snapshot.events].count("succeeded") == 1
    again = coordinator.request_cancellation("session-a", snapshot.run_id)
    assert again.state == "succeeded"
    assert again.result == snapshot.result


def test_tv07_preflight_rejection_and_unsupported_skip_lease_and_handler() -> None:
    rejected, rejected_handler, rejected_runtime, _clock = world()
    rejected_runtime.preflight_status = "rejected"
    assert rejected.submit("session-a", request()).state == "rejected"
    assert rejected_handler.calls == 0
    assert rejected_runtime.acquire_count == 0
    unsupported, unsupported_handler, unsupported_runtime, _clock = world()
    unsupported_runtime.preflight_status = "unsupported"
    assert unsupported.submit("session-a", request()).state == "unsupported"
    assert unsupported_handler.calls == 0
    assert unsupported_runtime.acquire_count == 0


def test_tv07_prestart_cancellation_prevents_execution() -> None:
    coordinator, handler, runtime, _clock = world()
    runtime.block = True

    def run() -> None:
        coordinator.submit("session-a", request())

    worker = threading.Thread(target=run)
    worker.start()
    assert runtime.entered.wait(timeout=2)
    snapshot = coordinator.snapshot("session-a", "run-1")
    cancelled = coordinator.request_cancellation("session-a", snapshot.run_id)
    runtime.release_gate.set()
    worker.join(timeout=2)
    assert cancelled.state == "cancelled"
    final = coordinator.snapshot("session-a", snapshot.run_id)
    assert final.state == "cancelled"
    assert handler.calls == 0
    assert runtime.acquire_count == 0


def test_tv07_running_cancellation_stays_nonterminal_until_quiescence() -> None:
    coordinator, handler, runtime, _clock = world()
    handler.block = True
    worker = threading.Thread(target=lambda: coordinator.submit("session-a", request()))
    worker.start()
    assert handler.entered.wait(timeout=2)
    mid = coordinator.request_cancellation("session-a", "run-1")
    assert mid.state == "cancelling"
    assert runtime.release_count == 0
    assert runtime.acquire_count == 1
    handler.release_gate.set()
    worker.join(timeout=2)
    final = coordinator.snapshot("session-a", "run-1")
    assert final.state == "cancelled"
    assert final.result is None
    assert runtime.release_count == 1
    assert runtime.quarantine_count == 0


def test_tv07_cancellation_before_commit_discards_provisional_success() -> None:
    coordinator, _handler, runtime, _clock = world()
    runtime.block_quiescence = True
    worker = threading.Thread(target=lambda: coordinator.submit("session-a", request()))
    worker.start()
    assert runtime.quiescence_entered.wait(timeout=2)
    coordinator.request_cancellation("session-a", "run-1")
    runtime.quiescence_release.set()
    worker.join(timeout=2)
    final = coordinator.snapshot("session-a", "run-1")
    assert final.state == "cancelled"
    assert final.result is None
    assert runtime.release_count == 1


def test_tv07_deadline_prevents_success_and_active_timeout_keeps_the_lease() -> None:
    coordinator, handler, runtime, clock = world()
    handler.clock = clock
    handler.advance_to = 5.0
    finished = coordinator.submit("session-a", request())
    assert finished.state == "failed"
    assert finished.diagnostic is not None
    assert finished.diagnostic.code == "TIME_LIMIT"
    assert finished.result is None or finished.result.terminal_state != "succeeded"
    assert runtime.release_count == 1

    blocked, blocked_handler, blocked_runtime, blocked_clock = world()
    blocked_handler.block = True
    worker = threading.Thread(target=lambda: blocked.submit("session-a", request()))
    worker.start()
    assert blocked_handler.entered.wait(timeout=2)
    blocked_clock.now = 5.0
    mid = blocked.evaluate_deadline("session-a", "run-1")
    assert mid.state == "cancelling"
    assert blocked_runtime.release_count == 0
    assert blocked_runtime.quarantine_count == 1
    assert blocked_runtime.leases[0] in blocked_runtime.quarantined
    blocked_handler.release_gate.set()
    worker.join(timeout=2)
    final = blocked.snapshot("session-a", "run-1")
    assert final.state == "failed"
    assert final.diagnostic is not None
    assert final.diagnostic.code == "TIME_LIMIT"
    assert blocked_runtime.release_count == 0


def test_tv07_uncertain_quiescence_quarantines_without_reuse() -> None:
    coordinator, handler, runtime, _clock = world()
    handler.block = True
    runtime.quiescent = False
    worker = threading.Thread(target=lambda: coordinator.submit("session-a", request()))
    worker.start()
    assert handler.entered.wait(timeout=2)
    handler.release_gate.set()
    worker.join(timeout=2)
    final = coordinator.snapshot("session-a", "run-1")
    assert final.state == "cancelling"
    assert runtime.release_count == 0
    assert runtime.quarantine_count == 1
    with pytest.raises(RuntimeError):
        runtime.release(runtime.leases[0])


def test_tv07_cleanup_failure_is_not_success_or_safe_cancellation() -> None:
    coordinator, _handler, runtime, _clock = world()
    runtime.cleanup_ok = False
    final = coordinator.submit("session-a", request())
    assert final.state == "failed"
    assert final.diagnostic is not None
    assert final.diagnostic.code == "CLEANUP_FAILURE"
    assert runtime.release_count == 0
    assert runtime.quarantine_count == 1


@pytest.mark.parametrize("status", ["fail", "not_run", "not_applicable"])
def test_tv07_bad_mandatory_checks_prevent_success(status: str) -> None:
    handler = EchoHandler()
    handler.checks = (check(status),)
    coordinator, _handler, runtime, _clock = world(handler=handler)
    final = coordinator.submit("session-a", request())
    assert final.state == "failed"
    assert final.result is not None
    assert final.result.terminal_state == "failed"
    assert final.result.checks[0].status == status
    assert runtime.release_count == 1


def test_tv07_missing_mandatory_check_and_invalid_output_prevent_success() -> None:
    missing = EchoHandler()
    missing.checks = ()
    coordinator, _handler, runtime, _clock = world(handler=missing)
    final = coordinator.submit("session-a", request())
    assert final.state == "failed"
    assert final.diagnostic is not None
    assert final.diagnostic.code == "OUTPUT_CONTRACT"
    assert runtime.release_count == 1
    invalid = EchoHandler()
    invalid.outputs = ()
    invalid.checks = (check("pass"),)
    # HandlerResult forbids an output-less success; use a wrong id via the default path
    # by substituting a non-required payload through an empty required match.
    from utm_lab.contracts.records import OutputValue
    from utm_lab.contracts.scalars import ScalarValue

    invalid.outputs = (
        OutputValue(
            output_id="other",
            scalar=ScalarValue(state="finite", value=1, unit="count"),
        ),
    )
    other, _other_handler, other_runtime, _clock = world(handler=invalid)
    rejected = other.submit("session-a", request())
    assert rejected.state == "failed"
    assert rejected.diagnostic is not None
    assert rejected.diagnostic.code == "OUTPUT_CONTRACT"
    assert other_runtime.release_count == 1


def test_tv07_stale_progress_and_bounds_do_not_change_terminal_state() -> None:
    coordinator, _handler, _runtime, _clock = world(max_events=2)
    final = coordinator.submit("session-a", request())
    assert final.state == "succeeded"
    assert len(final.events) <= 2
    progress = coordinator.record_progress(
        "session-a",
        final.run_id,
        ProgressEvent(stage_id="late", completed=None, total=None),
    )
    assert progress.state == "succeeded"
    assert progress.progress == ()
    assert progress.result == final.result


def test_tv07_oversized_result_is_rejected() -> None:
    from tests.fixtures.mode_a import synthetic_experiment

    coordinator, handler, runtime, _clock = world(
        experiment=synthetic_experiment(max_inline_result_bytes=32),
    )
    final = coordinator.submit("session-a", request())
    assert handler.calls == 1
    assert final.state == "failed"
    assert final.diagnostic is not None
    assert final.diagnostic.code == "RESOURCE_LIMIT"
    assert runtime.release_count == 1
