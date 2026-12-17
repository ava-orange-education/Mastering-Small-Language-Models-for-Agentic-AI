"""Independent fixtures for the scoped synthetic memory read."""

import json

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import scoped_memory_read as memory
from utm_lab.estimates.scoped_memory_read import FIXTURE, estimate_scoped_memory

_EXCLUDED_STATUSES = ("provisional", "superseded", "revoked")


def _ids(scope: str, as_of: int) -> list[str]:
    result = estimate_scoped_memory({"scope": scope, "as_of": as_of})
    return [record.record_id for record in result.records]


def _blob(scope: str, as_of: int) -> str:
    result = estimate_scoped_memory({"scope": scope, "as_of": as_of})
    return json.dumps(result.model_dump(mode="json"), ensure_ascii=True)


def test_scope_and_expiry_boundaries_keep_declaration_order() -> None:
    assert _ids("scope_a", 9) == ["a_current", "a_stable"]
    assert estimate_scoped_memory({"scope": "scope_a", "as_of": 9}).returned_count == 2
    assert _ids("scope_a", 10) == ["a_stable"]
    assert estimate_scoped_memory({"scope": "scope_a", "as_of": 10}).returned_count == 1
    assert _ids("scope_b", 9) == ["b_current"]
    assert estimate_scoped_memory({"scope": "scope_b", "as_of": 9}).returned_count == 1
    assert _ids("scope_c", 9) == []
    assert estimate_scoped_memory({"scope": "scope_c", "as_of": 9}).returned_count == 0
    assert _ids("scope_a", 3) == ["a_current", "a_stable", "a_expired"]
    assert _ids("scope_a", 4) == ["a_current", "a_stable"]
    assert _ids("scope_a", 0) == ["a_current", "a_stable", "a_expired"]
    assert _ids("scope_a", 16) == ["a_stable"]
    for tick in range(17):
        returned = set(_ids("scope_a", tick))
        assert {"a_provisional", "a_old", "a_revoked"}.isdisjoint(returned)
        for record in FIXTURE:
            if record.status in _EXCLUDED_STATUSES:
                assert record.record_id not in returned


def test_reads_leave_the_fixture_unchanged_and_hide_exclusions() -> None:
    snapshot = tuple(
        (record.record_id, record.scope, record.status, record.expires_at, record.content)
        for record in FIXTURE
    )
    identity = FIXTURE
    for scope in ("scope_a", "scope_b", "scope_c"):
        for tick in (0, 3, 4, 9, 10, 16):
            result = estimate_scoped_memory({"scope": scope, "as_of": tick})
            returned = {record.record_id for record in result.records}
            text = json.dumps(result.model_dump(mode="json"), ensure_ascii=True)
            for record in FIXTURE:
                if record.record_id in returned:
                    assert record.record_id in text and record.content in text
                else:
                    assert record.record_id not in text and record.content not in text
    assert FIXTURE is identity
    assert snapshot == tuple(
        (record.record_id, record.scope, record.status, record.expires_at, record.content)
        for record in FIXTURE
    )


def test_malformed_requests_are_rejected_before_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(memory, "select_records", lambda *_args: calls.append(1))
    rejected = (
        {"scope": "scope_d", "as_of": 9},
        {"scope": True, "as_of": 9},
        {"scope": "x" * 17, "as_of": 9},
        {"scope": None, "as_of": 9},
        {"scope": "scope_a", "as_of": -1},
        {"scope": "scope_a", "as_of": 17},
        {"scope": "scope_a", "as_of": True},
        {"scope": "scope_a", "as_of": 9.0},
        {"scope": "scope_a", "as_of": "9"},
        {"scope": "scope_a", "as_of": None},
        {"scope": "scope_a", "as_of": 9, "retry": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_scoped_memory(values)
    assert calls == []
    monkeypatch.undo()
    assert estimate_scoped_memory({"scope": "scope_a", "as_of": 0}).returned_count == 3
    assert estimate_scoped_memory({"scope": "scope_a", "as_of": 16}).returned_count == 1
    assert "a_stable" in _blob("scope_a", 9)
    assert "a_expired" not in _blob("scope_a", 9)
