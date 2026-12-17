"""Thin Mode A handler for packed causal sequences."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import PACKED_EXPERIMENT_ID
from utm_lab.estimates.packed_causal_sequences import (
    PackedCausalResult,
    estimate_packed_causal_sequences,
    restore_sequences,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = (
    "packed_tokens",
    "attention_mask",
    "real_tokens",
    "padding_slots",
    "valid_targets",
    "block_count",
)
_IGNORED_LABEL = -100


class PackedCausalSequencesHandler:
    """Pack one admitted request and check shapes, masks, labels, and counts."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        parameters = context.resolved_request.parameters
        estimate = estimate_packed_causal_sequences(parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate, parameters))


def _passed_checks(
    estimate: PackedCausalResult,
    parameters: dict[str, object],
) -> tuple[CheckEvidence, ...]:
    present = {output.output_id for output in estimate.outputs}
    complete = _properties_hold(estimate, present, parameters)
    summary = (
        "block shapes, sequence preservation, positions, segments, binary permissions, "
        "shifted labels, and aggregate counts agree"
    )
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != PACKED_EXPERIMENT_ID:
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
                    actual_summary=summary if complete else "the packed outputs failed validation",
                    reason=None if complete else "the packed outputs failed validation",
                )
            )
    return tuple(evidence)


def _properties_hold(
    estimate: PackedCausalResult,
    present: set[str],
    parameters: dict[str, object],
) -> bool:
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    token_ids = parameters.get("token_ids")
    lengths = parameters.get("sequence_lengths")
    if not isinstance(token_ids, (list, tuple)) or not isinstance(lengths, (list, tuple)):
        return False
    if restore_sequences(token_ids, lengths) != estimate.sequences:  # type: ignore[arg-type]
        return False
    if estimate.block_length != parameters.get("block_length"):
        return False
    if estimate.pad_id != parameters.get("pad_id"):
        return False
    length = estimate.block_length
    if length <= 0:
        return False
    real_tokens = sum(len(sequence) for sequence in estimate.sequences)
    valid_targets = sum(len(sequence) - 1 for sequence in estimate.sequences)
    if estimate.real_tokens != real_tokens or estimate.valid_targets != valid_targets:
        return False
    if estimate.real_tokens + estimate.padding_slots != len(estimate.blocks) * length:
        return False
    if not _blocks_hold(estimate):
        return False
    return _outputs_match(estimate)


def _blocks_hold(estimate: PackedCausalResult) -> bool:
    length = estimate.block_length
    recovered: list[tuple[int, ...]] = []
    for block in estimate.blocks:
        if len(block.input_ids) != length or len(block.position_ids) != length:
            return False
        if len(block.segment_ids) != length or len(block.labels) != length:
            return False
        if len(block.mask) != length or any(len(row) != length for row in block.mask):
            return False
        if not _segments_hold(block.segment_ids, block.position_ids):
            return False
        if not _labels_hold(block.input_ids, block.segment_ids, block.labels):
            return False
        if not _mask_holds(block.segment_ids, block.mask):
            return False
        recovered.extend(_sequences_in(block.input_ids, block.segment_ids))
    return tuple(recovered) == estimate.sequences


def _segments_hold(segment_ids: tuple[int, ...], position_ids: tuple[int, ...]) -> bool:
    seen = -1
    for index, segment in enumerate(segment_ids):
        if segment < 0:
            if segment != -1 or position_ids[index] != 0:
                return False
            if any(later >= 0 for later in segment_ids[index + 1 :]):
                return False
            continue
        if segment == seen:
            if position_ids[index] != position_ids[index - 1] + 1:
                return False
        elif segment == seen + 1:
            if position_ids[index] != 0:
                return False
            seen = segment
        else:
            return False
    if seen == -1 and any(segment >= 0 for segment in segment_ids):
        return False
    return seen >= 0 or all(segment == -1 for segment in segment_ids)


def _labels_hold(
    input_ids: tuple[int, ...],
    segment_ids: tuple[int, ...],
    labels: tuple[int, ...],
) -> bool:
    for index, label in enumerate(labels):
        nxt = index + 1
        same = (
            nxt < len(segment_ids)
            and segment_ids[index] >= 0
            and segment_ids[index] == segment_ids[nxt]
        )
        expected = input_ids[nxt] if same else _IGNORED_LABEL
        if label != expected:
            return False
    return True


def _mask_holds(segment_ids: tuple[int, ...], mask: tuple[tuple[int, ...], ...]) -> bool:
    for query, segment in enumerate(segment_ids):
        for key, bit in enumerate(mask[query]):
            if bit not in {0, 1}:
                return False
            if segment < 0:
                expected = 1 if query == key else 0
            elif key <= query and segment_ids[key] == segment:
                expected = 1
            else:
                expected = 0
            if bit != expected:
                return False
    return True


def _sequences_in(input_ids: tuple[int, ...], segment_ids: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    groups: list[tuple[int, ...]] = []
    current: list[int] = []
    active: int | None = None
    for token, segment in zip(input_ids, segment_ids, strict=True):
        if segment < 0:
            if current:
                groups.append(tuple(current))
                current = []
                active = None
            continue
        if active is None or segment != active:
            if current:
                groups.append(tuple(current))
            current = [token]
            active = segment
        else:
            current.append(token)
    if current:
        groups.append(tuple(current))
    return tuple(groups)


def _outputs_match(estimate: PackedCausalResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    tokens = outputs["packed_tokens"].table
    mask = outputs["attention_mask"].table
    if tokens is None or mask is None:
        return False
    expected_tokens = [
        (block_index, offset, token, position, segment, label)
        for block_index, block in enumerate(estimate.blocks)
        for offset, (token, position, segment, label) in enumerate(
            zip(block.input_ids, block.position_ids, block.segment_ids, block.labels, strict=True)
        )
    ]
    if [tuple(cell.value for cell in row) for row in tokens.rows] != expected_tokens:
        return False
    expected_mask = [
        (block_index, query, key, bit)
        for block_index, block in enumerate(estimate.blocks)
        for query, row in enumerate(block.mask)
        for key, bit in enumerate(row)
    ]
    if [tuple(cell.value for cell in row) for row in mask.rows] != expected_mask:
        return False
    counts = {
        "real_tokens": estimate.real_tokens,
        "padding_slots": estimate.padding_slots,
        "valid_targets": estimate.valid_targets,
        "block_count": len(estimate.blocks),
    }
    for output_id, expected in counts.items():
        scalar = outputs[output_id].scalar
        if scalar is None or scalar.state != "finite" or scalar.value != expected:
            return False
    return True
