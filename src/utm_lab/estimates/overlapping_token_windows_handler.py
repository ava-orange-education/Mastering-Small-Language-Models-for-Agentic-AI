"""Thin Mode A handler for overlapping token windows."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import WINDOW_EXPERIMENT_ID
from utm_lab.estimates.overlapping_token_windows import (
    OverlappingWindowResult,
    _accounting,
    estimate_overlapping_windows,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "spans",
    "tokens",
    "chunk_count",
    "input_token_count",
    "emitted_token_count",
    "overlap_overhead",
    "stride",
)
_SUMMARY = (
    "source preservation, ordered half-open spans, exact slices, stride, "
    "final-window termination, full source coverage, chunk count, emitted count, "
    "and overlap overhead hold"
)


class OverlappingWindowHandler:
    """Materialize one windowing result and check its coverage evidence."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_overlapping_windows(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: OverlappingWindowResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != WINDOW_EXPERIMENT_ID:
            continue
        for declared in experiment.relevant_checks:
            if declared.scope != "per_run" or not declared.mandatory:
                continue
            evidence.append(
                CheckEvidence(
                    check_id=declared.check_id,
                    revision=declared.revision,
                    scope=declared.scope,
                    status="pass" if complete else "fail",
                    mandatory=True,
                    expected_summary=_SUMMARY,
                    actual_summary=_SUMMARY if complete else "the window outputs failed validation",
                    reason=None if complete else "the window outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: OverlappingWindowResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.source_id == "" or estimate.stride != estimate.w - estimate.o:
        return False
    if estimate.stride < 1:
        return False
    count, emitted, overhead = _accounting(len(estimate.token_ids), estimate.w, estimate.o)
    if (
        estimate.input_token_count != len(estimate.token_ids)
        or estimate.chunk_count != count
        or estimate.emitted_token_count != emitted
        or estimate.overlap_overhead != overhead
        or len(estimate.windows) != count
    ):
        return False
    if not _windows_hold(estimate):
        return False
    return _outputs_match(estimate)


def _windows_hold(estimate: OverlappingWindowResult) -> bool:
    length = estimate.input_token_count
    if length == 0:
        return estimate.windows == () and estimate.emitted_token_count == 0
    covered: set[int] = set()
    previous_end = -1
    for index, window in enumerate(estimate.windows):
        if window.source_id != estimate.source_id:
            return False
        if window.end != min(window.start + estimate.w, length):
            return False
        if window.tokens != estimate.token_ids[window.start : window.end]:
            return False
        if index == 0 and window.start != 0:
            return False
        if index > 0 and window.start != estimate.windows[index - 1].start + estimate.stride:
            return False
        if previous_end == length:
            return False
        previous_end = window.end
        covered.update(range(window.start, window.end))
    if previous_end != length:
        return False
    if covered != set(range(length)):
        return False
    emitted = sum(len(window.tokens) for window in estimate.windows)
    return emitted == estimate.emitted_token_count and emitted - length == estimate.overlap_overhead


def _outputs_match(estimate: OverlappingWindowResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    spans = outputs["spans"].table
    tokens = outputs["tokens"].table
    if spans is None or tokens is None:
        return False
    if len(spans.rows) != estimate.chunk_count:
        return False
    for index, (row, window) in enumerate(zip(spans.rows, estimate.windows, strict=True)):
        if (row[0].value, row[1].value, row[2].value) != (index, window.start, window.end):
            return False
    flat = [
        (index, offset, token)
        for index, window in enumerate(estimate.windows)
        for offset, token in enumerate(window.tokens)
    ]
    if len(tokens.rows) != len(flat):
        return False
    for row, expected in zip(tokens.rows, flat, strict=True):
        if (row[0].value, row[1].value, row[2].value) != expected:
            return False
    return (
        _scalar(outputs["chunk_count"].scalar, estimate.chunk_count)
        and _scalar(outputs["input_token_count"].scalar, estimate.input_token_count)
        and _scalar(outputs["emitted_token_count"].scalar, estimate.emitted_token_count)
        and _scalar(outputs["overlap_overhead"].scalar, estimate.overlap_overhead)
        and _scalar(outputs["stride"].scalar, estimate.stride)
    )


def _scalar(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
