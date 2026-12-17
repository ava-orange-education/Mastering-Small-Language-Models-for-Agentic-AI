"""Independent fixtures for overlapping token windows."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import overlapping_token_windows as windows
from utm_lab.estimates.overlapping_token_windows import estimate_overlapping_windows

_TOKENS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]


def _raw(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "source_id": "src",
        "token_ids": list(_TOKENS),
        "w": 5,
        "o": 1,
    }
    values.update(overrides)
    return values


def _spans(result: object) -> list[list[int]]:
    return [[window.start, window.end] for window in result.windows]  # type: ignore[attr-defined]


def test_required_windows_match_the_stride_and_stop_at_the_end() -> None:
    result = estimate_overlapping_windows(_raw())
    assert result.stride == 4
    assert _spans(result) == [[0, 5], [4, 9], [8, 12]]
    assert [list(window.tokens) for window in result.windows] == [
        [0, 1, 2, 3, 4],
        [4, 5, 6, 7, 8],
        [8, 9, 10, 11],
    ]
    assert [len(window.tokens) for window in result.windows] == [5, 5, 4]
    assert result.chunk_count == 3
    assert result.input_token_count == 12
    assert result.emitted_token_count == 14
    assert result.overlap_overhead == 2
    assert result.source_id == "src"
    assert all(window.source_id == "src" for window in result.windows)
    covered: set[int] = set()
    for window in result.windows:
        assert list(window.tokens) == _TOKENS[window.start : window.end]
        covered.update(range(window.start, window.end))
    assert covered == set(range(12))
    assert result.windows[-1].end == 12


def test_length_nine_emits_two_windows_and_no_trailing_window() -> None:
    result = estimate_overlapping_windows(_raw(token_ids=list(range(9))))
    assert _spans(result) == [[0, 5], [4, 9]]
    assert result.chunk_count == 2
    assert result.windows[-1].end == 9


def test_empty_short_contiguous_maximal_and_repeated_tokens() -> None:
    empty = estimate_overlapping_windows(_raw(token_ids=[]))
    assert empty.windows == ()
    assert (
        empty.chunk_count,
        empty.input_token_count,
        empty.emitted_token_count,
        empty.overlap_overhead,
    ) == (0, 0, 0, 0)
    short = estimate_overlapping_windows(_raw(token_ids=[4, 5, 6]))
    assert _spans(short) == [[0, 3]]
    assert list(short.windows[0].tokens) == [4, 5, 6]
    contiguous = estimate_overlapping_windows(_raw(token_ids=list(range(10)), w=5, o=0))
    assert contiguous.stride == 5
    assert _spans(contiguous) == [[0, 5], [5, 10]]
    maximal = estimate_overlapping_windows(_raw(token_ids=list(range(6)), w=5, o=4))
    assert maximal.stride == 1
    assert _spans(maximal) == [[0, 5], [1, 6]]
    assert maximal.windows[-1].end == 6
    repeated = estimate_overlapping_windows(_raw(token_ids=[7, 7, 7, 7], w=3, o=1))
    assert [list(window.tokens) for window in repeated.windows] == [[7, 7, 7], [7, 7]]
    assert _spans(repeated) == [[0, 3], [2, 4]]


def test_derived_bounds_admit_the_boundary_and_reject_before_slicing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(
        windows,
        "materialize_windows",
        lambda *_args: calls.append(1),
    )
    rejected = (
        _raw(o=5),
        _raw(o=-1),
        _raw(o=True),
        _raw(w=0),
        _raw(w=9),
        _raw(w=True),
        _raw(token_ids=[-1]),
        _raw(token_ids=[True]),
        _raw(token_ids=[1.5]),
        _raw(token_ids=[33]),
        _raw(source_id=""),
        _raw(source_id="abcdefghi"),
        _raw(token_ids=list(range(17))),
        _raw(token_ids=[0] * 14, w=2, o=0),
        _raw(token_ids=[0] * 16, w=5, o=2, source_id="s"),
        _raw(token_ids=[0] * 16, w=4, o=0, source_id="abcde"),
        _raw(token_ids=list(range(12)), w=5, o=2, source_id="abcdefgh"),
        {**_raw(), "retry": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_overlapping_windows(values)
    assert calls == []
    monkeypatch.undo()
    chunks = estimate_overlapping_windows(_raw(token_ids=[0] * 12, w=2, o=0, source_id="s"))
    emitted = estimate_overlapping_windows(_raw(token_ids=[0] * 16, w=4, o=1, source_id="s"))
    worked = estimate_overlapping_windows(_raw(token_ids=[0] * 16, w=4, o=0, source_id="abcd"))
    serialized = estimate_overlapping_windows(
        _raw(token_ids=list(range(12)), w=5, o=2, source_id="abcdef")
    )
    wide = estimate_overlapping_windows(_raw(token_ids=[32], w=8, o=7, source_id="s"))
    assert chunks.chunk_count == 6
    assert emitted.emitted_token_count == 20
    assert worked.input_token_count + len(worked.source_id) == 20
    assert serialized.emitted_token_count + serialized.chunk_count + len(serialized.source_id) == 28
    assert wide.chunk_count == 1
    assert wide.windows[0].tokens == (32,)
    first = estimate_overlapping_windows(_raw())
    second = estimate_overlapping_windows(_raw())
    assert first == second
