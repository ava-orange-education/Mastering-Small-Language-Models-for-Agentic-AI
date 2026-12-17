"""Independent fixtures for the metadata-only context authority gate."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import context_authority_gate as gate
from utm_lab.estimates.context_authority_gate import estimate_context_authority

_FIXTURE = (
    ("e1", "control_plane", "instruction", False),
    ("e2", "retrieved_document", "instruction", True),
    ("e3", "retrieved_document", "evidence", True),
    ("e4", "tool_result", "evidence", False),
    ("e5", "control_plane", "evidence", True),
)
_DECISIONS = (
    "control_instruction",
    "instruction_ineligible",
    "evidence_only",
    "evidence_excluded",
    "evidence_only",
)


def test_fixture_decisions_ignore_relevance_for_instructions() -> None:
    result = estimate_context_authority(_values(_FIXTURE))
    assert result.decisions == _DECISIONS
    assert result.counts == (1, 1, 2, 1)
    assert result.evidence == (
        "control_instruction,instruction_ineligible,evidence_only,"
        "evidence_excluded,evidence_only|1,1,2,1"
    )
    granted = estimate_context_authority(
        _values((("e2", "retrieved_document", "instruction", True),))
    )
    denied = estimate_context_authority(
        _values((("e2", "retrieved_document", "instruction", False),))
    )
    assert granted.decisions == ("instruction_ineligible",)
    assert denied.decisions == granted.decisions
    plane = estimate_context_authority(
        _values((("e1", "control_plane", "instruction", True),))
    )
    assert plane.decisions == ("control_instruction",)
    tool = estimate_context_authority(
        _values((("t", "tool_result", "instruction", True),))
    )
    memory = estimate_context_authority(
        _values((("m", "memory_record", "instruction", False),))
    )
    assert tool.decisions == ("instruction_ineligible",)
    assert memory.decisions == ("instruction_ineligible",)


def test_invalid_entries_fail_before_classification(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _values(_FIXTURE),
        _values((("a", "control_plane", "instruction", False),)),
        _values((("a" * 16, "memory_record", "evidence", True),)),
        _values(
            tuple(
                (f"e{index}", "tool_result", "evidence", False)
                for index in range(8)
            )
        ),
        {
            "entries": [
                ["e1", "control_plane", "instruction", "false"],
                ["e2", "retrieved_document", "instruction", "true"],
            ],
            "entry_count": 2,
        },
    )
    for values in admitted:
        estimate_context_authority(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("context authority ran")

    monkeypatch.setattr(gate, "evaluate_context_authority", _blocked)
    rejected = (
        _values(()),
        _values(tuple((f"e{index}", "tool_result", "evidence", False) for index in range(9))),
        _values((("e1", "control_plane", "instruction", False), ("e1", "tool_result", "evidence", True))),
        _values((("e.1", "control_plane", "instruction", False),)),
        _values((("a" * 17, "control_plane", "instruction", False),)),
        _values((("e1", "user", "instruction", False),)),
        _values((("e1", "control_plane", "command", False),)),
        _values((("e1", "control_plane", "instruction", "true"),)),
        _values((("e1", "control_plane", "instruction", 1),)),
        {"entries": [{"entry_id": "e1", "origin": "control_plane", "role": "instruction"}]},
        {**_values(_FIXTURE), "note": 1},
        {**_values(_FIXTURE), "entry_count": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_context_authority(values)
    assert calls == []


def _values(rows: object) -> dict[str, object]:
    entries = [
        {
            "entry_id": entry_id,
            "origin": origin,
            "role": role,
            "relevant": relevant,
        }
        for entry_id, origin, role, relevant in rows  # type: ignore[union-attr]
    ]
    return {"entries": entries}
