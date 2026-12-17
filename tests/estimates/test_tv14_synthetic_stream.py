"""Independent fixtures for synthetic stream counts and timings."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates import synthetic_stream_metrics as stream
from utm_lab.estimates.synthetic_stream_metrics import estimate_synthetic_stream

_REFERENCE = (
    (105, "metadata"),
    (108, "heartbeat"),
    (112, "token"),
    (142, "token"),
    (177, "token"),
)


def test_reference_stream_counts_lines_and_token_gaps() -> None:
    measured = estimate_synthetic_stream(_values(100, 190, _REFERENCE))
    assert measured.line_count == 5
    assert measured.token_count == 3
    assert measured.time_to_first_line == 5
    assert measured.time_to_first_token == 12
    assert measured.time_to_final_token == 77
    assert measured.close_duration == 90
    assert measured.intervals == (30, 35)
    assert measured.evidence == "5|3|5|12|77|90|30,35"
    spanned = estimate_synthetic_stream(
        _values(100, 200, ((110, "token"), (120, "heartbeat"), (150, "token")))
    )
    assert spanned.line_count == 3 and spanned.token_count == 2
    assert spanned.intervals == (40,)
    assert spanned.time_to_first_line == 10
    assert spanned.time_to_final_token == 50


def test_missing_tokens_and_ties_follow_the_denominator_rules() -> None:
    metadata = estimate_synthetic_stream(_values(100, 190, ((105, "metadata"), (108, "heartbeat"))))
    assert metadata.line_count == 2 and metadata.token_count == 0
    assert metadata.time_to_first_line == 5
    assert metadata.time_to_first_token is None and metadata.time_to_final_token is None
    assert metadata.intervals == ()
    assert metadata.evidence == "2|0|5|no_tokens|no_tokens|90|"
    empty = estimate_synthetic_stream(_values(100, 190, ()))
    assert empty.line_count == 0 and empty.token_count == 0
    assert empty.time_to_first_line is None
    assert empty.time_to_first_token is None and empty.time_to_final_token is None
    assert empty.close_duration == 90 and empty.intervals == ()
    assert empty.evidence == "0|0|no_events|no_tokens|no_tokens|90|"
    single = estimate_synthetic_stream(_values(100, 190, ((112, "token"),)))
    assert single.line_count == 1 and single.token_count == 1
    assert single.time_to_first_line == 12
    assert single.time_to_first_token == 12 and single.time_to_final_token == 12
    assert single.intervals == ()
    tied = estimate_synthetic_stream(_values(100, 190, ((112, "token"), (112, "token"))))
    assert tied.intervals == (0,)
    assert tied.time_to_first_token == 12 and tied.time_to_final_token == 12
    endpoint = estimate_synthetic_stream(_values(100, 100, ((100, "token"),)))
    assert endpoint.time_to_first_line == 0 and endpoint.close_duration == 0


def test_malformed_streams_fail_before_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    admitted = (
        _values(0, 0, ()),
        _values(1_000_000, 1_000_000, ((1_000_000, "token"),)),
        _values(0, 7, tuple((index, "token") for index in range(8))),
    )
    for values in admitted:
        estimate_synthetic_stream(values)
    calls: list[int] = []

    def _blocked(*_args: object) -> object:
        calls.append(1)
        raise AssertionError("stream measurement ran")

    monkeypatch.setattr(stream, "evaluate_synthetic_stream", _blocked)
    rejected = (
        _values(100, 190, ((112, "done"),)),
        _values(100, 190, ((142, "token"), (112, "token"))),
        _values(100, 190, ((99, "token"),)),
        _values(100, 190, ((191, "token"),)),
        _values(190, 100, ()),
        _values(100, 190, ((112, True),)),
        _values(100.0, 190, ()),
        _values(-1, 190, ()),
        _values(1_000_001, 1_000_001, ()),
        _values(0, 8, tuple((index, "token") for index in range(9))),
        {"submission_ms": 100, "close_ms": 190},
        {**_values(100, 190, ()), "note": 1},
        {**_values(100, 190, _REFERENCE), "event_count": 1},
    )
    for values in rejected:
        with pytest.raises(ContractViolation):
            estimate_synthetic_stream(values)
    assert calls == []


def _values(submission: object, close: object, events: object) -> dict[str, object]:
    rows = [
        {"timestamp_ms": timestamp, "kind": kind}
        for timestamp, kind in events  # type: ignore[union-attr]
    ]
    return {"submission_ms": submission, "close_ms": close, "events": rows}
