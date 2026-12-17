"""Thin Mode A handler for symmetric granularity comparison."""

import math

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import SYMMETRIC_EXPERIMENT_ID
from utm_lab.estimates.symmetric_granularity import (
    ScaleBlock,
    SymmetricGranularityResult,
    _mse,
    _quantize,
    estimate_symmetric_granularity,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "scale_boundaries",
    "tensor_codes",
    "tensor_reconstructed",
    "tensor_mse",
    "tensor_scale_count",
    "channel_codes",
    "channel_reconstructed",
    "channel_mse",
    "channel_scale_count",
    "group_codes",
    "group_reconstructed",
    "group_mse",
    "group_scale_count",
    "code_limit",
    "d_out",
    "d_in",
)
_TOLERANCE = 1e-12
_NAMES = ("tensor", "channel", "group")


class SymmetricGranularityHandler:
    """Compare three symmetric schemes and check scales, codes, and MSE."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_symmetric_granularity(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: SymmetricGranularityResult) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present)
    summary = (
        "shapes, scale coverage, finite positive scales, code ranges, reconstruction, "
        "and element-weighted MSE agree"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != SYMMETRIC_EXPERIMENT_ID:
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
                    expected_summary=summary,
                    actual_summary=summary if complete else "the granularity outputs failed validation",
                    reason=None if complete else "the granularity outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: SymmetricGranularityResult, present: set[str]) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    d_out = len(estimate.weights)
    d_in = len(estimate.weights[0]) if d_out else 0
    if d_out == 0 or d_in == 0 or estimate.code_limit < 1:
        return False
    matrices = (
        (estimate.tensor_codes, estimate.tensor_reconstructed, estimate.tensor_mse),
        (estimate.channel_codes, estimate.channel_reconstructed, estimate.channel_mse),
        (estimate.group_codes, estimate.group_reconstructed, estimate.group_mse),
    )
    for codes, reconstructed, mse in matrices:
        if len(codes) != d_out or len(reconstructed) != d_out:
            return False
        if any(len(row) != d_in for row in codes) or any(len(row) != d_in for row in reconstructed):
            return False
        if not math.isfinite(mse) or mse < 0.0 or not _close(mse, _mse(estimate.weights, reconstructed)):
            return False
    if not _coverage_holds(estimate.blocks, d_out, d_in, estimate.group_width):
        return False
    for block in estimate.blocks:
        if not math.isfinite(block.scale) or block.scale <= 0.0:
            return False
        if not _block_matches(estimate, block):
            return False
    counts = tuple(sum(block.scheme == scheme for block in estimate.blocks) for scheme in range(3))
    return counts == (1, d_out, _group_count(d_out, d_in, estimate.group_width)) and _outputs_match(
        estimate,
        counts,
    )


def _coverage_holds(
    blocks: tuple[ScaleBlock, ...],
    d_out: int,
    d_in: int,
    group_width: int,
) -> bool:
    for scheme in range(3):
        covered = [[0 for _ in range(d_in)] for _ in range(d_out)]
        selected = [block for block in blocks if block.scheme == scheme]
        for block in selected:
            if not _interval_ok(block, d_out, d_in, group_width, scheme):
                return False
            for row in range(block.row_start, block.row_end):
                for col in range(block.col_start, block.col_end):
                    if covered[row][col] == 1:
                        return False
                    covered[row][col] = 1
        if any(item != 1 for row in covered for item in row):
            return False
    return True


def _interval_ok(block: ScaleBlock, d_out: int, d_in: int, group_width: int, scheme: int) -> bool:
    if block.row_start < 0 or block.col_start < 0:
        return False
    if block.row_end <= block.row_start or block.col_end <= block.col_start:
        return False
    if block.row_end > d_out or block.col_end > d_in:
        return False
    if scheme == 0:
        return (block.row_start, block.row_end, block.col_start, block.col_end) == (0, d_out, 0, d_in)
    if scheme == 1:
        return block.row_end == block.row_start + 1 and block.col_start == 0 and block.col_end == d_in
    width = block.col_end - block.col_start
    return (
        block.row_end == block.row_start + 1
        and width <= group_width
        and block.col_start % group_width == 0
    )


def _block_matches(estimate: SymmetricGranularityResult, block: ScaleBlock) -> bool:
    codes = (estimate.tensor_codes, estimate.channel_codes, estimate.group_codes)[block.scheme]
    reconstructed = (
        estimate.tensor_reconstructed,
        estimate.channel_reconstructed,
        estimate.group_reconstructed,
    )[block.scheme]
    for row in range(block.row_start, block.row_end):
        for col in range(block.col_start, block.col_end):
            code = codes[row][col]
            if type(code) is not int or code < -estimate.code_limit or code > estimate.code_limit:
                return False
            expected = _quantize(estimate.weights[row][col], block.scale, estimate.code_limit)
            if code != expected:
                return False
            if not _close(reconstructed[row][col], block.scale * code):
                return False
    return True


def _group_count(d_out: int, d_in: int, group_width: int) -> int:
    return d_out * ((d_in + group_width - 1) // group_width)


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_TOLERANCE, abs_tol=_TOLERANCE)


def _outputs_match(estimate: SymmetricGranularityResult, counts: tuple[int, int, int]) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    table = outputs["scale_boundaries"].table
    if table is None or len(table.rows) != len(estimate.blocks):
        return False
    expected_blocks = [
        (block.scheme, block.row_start, block.row_end, block.col_start, block.col_end, block.scale)
        for block in estimate.blocks
    ]
    if [tuple(cell.value for cell in row) for row in table.rows] != expected_blocks:
        return False
    matrices = {
        "tensor": (estimate.tensor_codes, estimate.tensor_reconstructed, estimate.tensor_mse),
        "channel": (estimate.channel_codes, estimate.channel_reconstructed, estimate.channel_mse),
        "group": (estimate.group_codes, estimate.group_reconstructed, estimate.group_mse),
    }
    for index, name in enumerate(_NAMES):
        codes, reconstructed, mse = matrices[name]
        if not _matrix_matches(outputs[f"{name}_codes"].table, codes):
            return False
        if not _matrix_matches(outputs[f"{name}_reconstructed"].table, reconstructed):
            return False
        scalar = outputs[f"{name}_mse"].scalar
        count = outputs[f"{name}_scale_count"].scalar
        if scalar is None or count is None or scalar.value != mse or count.value != counts[index]:
            return False
    limit = outputs["code_limit"].scalar
    rows = outputs["d_out"].scalar
    cols = outputs["d_in"].scalar
    return (
        limit is not None
        and rows is not None
        and cols is not None
        and limit.value == estimate.code_limit
        and rows.value == len(estimate.weights)
        and cols.value == len(estimate.weights[0])
    )


def _matrix_matches(table: object, matrix: tuple[tuple[int | float, ...], ...]) -> bool:
    if table is None or not hasattr(table, "rows"):
        return False
    expected = [
        (row_index, col_index, item)
        for row_index, row in enumerate(matrix)
        for col_index, item in enumerate(row)
    ]
    return [tuple(cell.value for cell in row) for row in table.rows] == expected
