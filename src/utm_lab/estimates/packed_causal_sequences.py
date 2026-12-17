"""Greedy packing of complete causal sequences into fixed blocks.

Sequences stay whole and keep their supplied order. A full block is flushed.
A partial block is flushed before a sequence that would exceed L, then padded
to L. The final partial block is flushed and padded. Position IDs restart at
zero for every sequence. Segment IDs restart at zero for every block. Padding
uses position 0 and segment -1.

A real query may attend to an earlier or current key in the same nonnegative
segment. A padding query may attend only to itself. Permission is 1 and
exclusion is 0. Labels are already shifted: the next token is the target only
when it exists and shares that nonnegative segment; otherwise the label is -100.

Empty inner sequences and sequences longer than L are rejected. Those
rejections are adaptations of the illustrative listing. An empty outer list
yields zero blocks. C04-W05 and Code 4.6.py, pp. 104-106, are the references.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.descriptors import ExperimentDescriptor
from utm_lab.contracts.errors import ContractViolation
from utm_lab.contracts.parameters import (
    resolve_parameters,
    validate_resolved_parameters,
)
from utm_lab.contracts.records import OutputValue
from utm_lab.contracts.scalars import ScalarValue
from utm_lab.contracts.units import PACKED_EXPERIMENT_ID
from utm_lab.estimates.causal_attention import _count, _table

_MAX_SEQUENCES = 8
_MAX_TOKEN_ID = 32
_MAX_TOKENS = 12
_MAX_BLOCK_LENGTH = 8
_MAX_BLOCKS = 6
_MAX_MASK_CELLS = 64
_MAX_WORK = 48
_MAX_SERIALIZED_ELEMENTS = 256
_SERIALIZED_CELL_BYTES = 100
_SERIALIZED_OVERHEAD_BYTES = 2_000
_IGNORED_LABEL = -100
_PAD_SEGMENT = -1
_LABEL = "deterministic packed causal sequences"
_DERIVED_INTS = ("sequence_count", "token_count", "block_count")
_DERIVED_LISTS = ("token_ids", "sequence_lengths")
_RECORDED_ASSUMPTIONS = (
    "Sequences are packed greedily in supplied order and are never split, truncated, reordered, or discarded.",
    "A full block is flushed. A partial block is flushed before a sequence that would exceed L, then padded.",
    "The final partial block is flushed and padded to L.",
    "Position IDs restart at zero for each sequence. Segment IDs restart at zero for each block.",
    "Padding uses position 0 and segment -1. A real token equal to pad_id stays real.",
    "Mask polarity is 1 for permitted and 0 for forbidden. A padding query attends only to itself.",
    "Labels are already shifted. The target is the next same-segment token, otherwise -100.",
    "Adaptation: empty inner sequences are rejected, and a sequence longer than L is rejected.",
    "An empty outer list yields zero blocks and zero aggregate counts.",
    (
        "Bounds: 8 sequences; token and pad IDs at most 32; 12 input tokens; "
        "L at most 8; 6 blocks; 64 mask cells; work is tokens * L, at most 48; "
        "serialized elements are blocks * (4 * L + L * L) + the token-ID sum, at most 256."
    ),
)


class PackedBlock(BaseModel):
    """One padded block and its dense causal permission mask."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_ids: tuple[int, ...]
    position_ids: tuple[int, ...]
    segment_ids: tuple[int, ...]
    labels: tuple[int, ...]
    mask: tuple[tuple[int, ...], ...]


class PackedCausalResult(BaseModel):
    """Packed blocks and the conserved token, padding, and target counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sequences: tuple[tuple[int, ...], ...]
    block_length: StrictInt
    pad_id: StrictInt
    blocks: tuple[PackedBlock, ...]
    real_tokens: StrictInt
    padding_slots: StrictInt
    valid_targets: StrictInt
    evidence_kind: StrictStr = "analytical"
    label: StrictStr = _LABEL
    assumptions: tuple[StrictStr, ...]
    outputs: tuple[OutputValue, ...]


def resolve_packed_causal_sequences(
    experiment: ExperimentDescriptor,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the request and its mask footprint before any mask is built."""
    supplied = dict(raw)
    claimed_ints = {key: supplied.pop(key, None) for key in _DERIVED_INTS}
    claimed_lists = {key: supplied.pop(key, None) for key in _DERIVED_LISTS}
    for key, value in claimed_ints.items():
        if key in raw and type(value) is not int:
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires an int")
    raw_sequences: object | None
    if "sequences" in supplied:
        raw_sequences = supplied.pop("sequences")
        _sequence_shape(raw_sequences)
    elif claimed_lists["token_ids"] is not None and claimed_lists["sequence_lengths"] is not None:
        raw_sequences = None
    else:
        raise ContractViolation("INVALID_PARAMETER", "sequences is required")
    if "block_length" in supplied:
        _block_length(supplied["block_length"])
    if "pad_id" in supplied:
        _pad_id(supplied["pad_id"])
    resolved = _checked(experiment, supplied)
    block_length = _block_length(resolved["block_length"])
    pad_id = _pad_id(resolved["pad_id"])
    if raw_sequences is None:
        parsed = _sequences_from_parts(
            claimed_lists["token_ids"],
            claimed_lists["sequence_lengths"],
            block_length,
        )
    else:
        parsed = _bounded_sequences(raw_sequences, block_length)
    block_count = _planned_blocks(tuple(len(item) for item in parsed), block_length)
    _bounds(parsed, block_length, pad_id, block_count)
    counts = {
        "sequence_count": len(parsed),
        "token_count": sum(len(item) for item in parsed),
        "block_count": block_count,
    }
    for key, value in counts.items():
        if claimed_ints[key] is not None and claimed_ints[key] != value:
            raise ContractViolation(
                "INVALID_PARAMETER",
                f"{key} does not match the supplied sequences",
            )
    flat = {
        "token_ids": tuple(token for sequence in parsed for token in sequence),
        "sequence_lengths": tuple(len(sequence) for sequence in parsed),
    }
    for key, value in flat.items():
        claimed = claimed_lists[key]
        if claimed is None:
            continue
        if isinstance(claimed, (str, bytes)) or not isinstance(claimed, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", f"{key} requires a list")
        if tuple(claimed) != value:
            raise ContractViolation(
                "INVALID_PARAMETER",
                f"{key} does not match the supplied sequences",
            )
    return _checked(experiment, {**resolved, **counts, **flat})


def estimate_packed_causal_sequences(
    raw: Mapping[str, Any] | None = None,
) -> PackedCausalResult:
    """Validate a packing request, then materialize only the admitted blocks."""
    experiment = _descriptor()
    resolved = resolve_packed_causal_sequences(experiment, {} if raw is None else raw)
    return _pack(experiment, resolved)


def _descriptor() -> ExperimentDescriptor:
    for experiment in load_catalog().discover():
        if experiment.experiment_id == PACKED_EXPERIMENT_ID:
            return experiment
    raise LookupError("packaged packed-sequence descriptor is missing")


def _checked(experiment: ExperimentDescriptor, values: Mapping[str, Any]) -> dict[str, Any]:
    resolved = resolve_parameters(
        experiment.parameter_specs,
        values,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )
    return validate_resolved_parameters(
        experiment.parameter_specs,
        resolved,
        mode="A",
        max_parameter_product=experiment.limits.max_parameter_product,
        product_parameter_keys=experiment.limits.product_parameter_keys,
    )


def _sequence_shape(value: object) -> None:
    if value is None:
        raise ContractViolation("INVALID_PARAMETER", "sequences rejects explicit null")
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "sequences requires a list")
    for sequence in value:
        if sequence is None:
            raise ContractViolation("INVALID_PARAMETER", "sequences rejects explicit null")
        if isinstance(sequence, (str, bytes)) or not isinstance(sequence, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", "sequences must be lists")
        if len(sequence) == 0:
            raise ContractViolation("INVALID_PARAMETER", "sequences must be nonempty")
        for token in sequence:
            if type(token) is not int:
                raise ContractViolation("INVALID_PARAMETER", "token ids must be integers")
            if token < 0:
                raise ContractViolation("INVALID_PARAMETER", "token ids must be nonnegative")


def _block_length(value: object) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "block_length requires an int")
    if value <= 0:
        raise ContractViolation("INVALID_PARAMETER", "block_length must be positive")
    return value


def _pad_id(value: object) -> int:
    if type(value) is not int:
        raise ContractViolation("INVALID_PARAMETER", "pad_id requires an int")
    if value < 0:
        raise ContractViolation("INVALID_PARAMETER", "pad_id must be nonnegative")
    return value


def _bounded_sequences(value: object, block_length: int) -> tuple[tuple[int, ...], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "sequences requires a list")
    parsed: list[tuple[int, ...]] = []
    for sequence in value:
        if sequence is None:
            raise ContractViolation("INVALID_PARAMETER", "sequences rejects explicit null")
        if isinstance(sequence, (str, bytes)) or not isinstance(sequence, (list, tuple)):
            raise ContractViolation("INVALID_PARAMETER", "sequences must be lists")
        if len(sequence) == 0:
            raise ContractViolation("INVALID_PARAMETER", "sequences must be nonempty")
        if len(sequence) > block_length:
            raise ContractViolation("INVALID_PARAMETER", "sequences exceed block length")
        tokens: list[int] = []
        for token in sequence:
            if type(token) is not int:
                raise ContractViolation("INVALID_PARAMETER", "token ids must be integers")
            if token < 0:
                raise ContractViolation("INVALID_PARAMETER", "token ids must be nonnegative")
            tokens.append(token)
        parsed.append(tuple(tokens))
    return tuple(parsed)


def _bounds(
    sequences: Sequence[Sequence[int]],
    block_length: int,
    pad_id: int,
    block_count: int,
) -> None:
    token_count = sum(len(sequence) for sequence in sequences)
    if len(sequences) > _MAX_SEQUENCES:
        raise ContractViolation("INVALID_PARAMETER", "sequence count exceeds the declared bound")
    if any(token > _MAX_TOKEN_ID for sequence in sequences for token in sequence):
        raise ContractViolation("INVALID_PARAMETER", "token ids exceed the declared bound")
    if pad_id > _MAX_TOKEN_ID:
        raise ContractViolation("INVALID_PARAMETER", "pad id exceeds the declared bound")
    if token_count > _MAX_TOKENS:
        raise ContractViolation("INVALID_PARAMETER", "input tokens exceed the declared bound")
    if block_length > _MAX_BLOCK_LENGTH:
        raise ContractViolation("INVALID_PARAMETER", "block length exceeds the declared bound")
    if block_count > _MAX_BLOCKS:
        raise ContractViolation("INVALID_PARAMETER", "block count exceeds the declared bound")
    if block_count * block_length * block_length > _MAX_MASK_CELLS:
        raise ContractViolation("INVALID_PARAMETER", "mask cells exceed the declared bound")
    if _work(token_count, block_length) > _MAX_WORK:
        raise ContractViolation("INVALID_PARAMETER", "packing work exceeds the declared bound")
    if _serialized_elements(sequences, block_length, block_count) > _MAX_SERIALIZED_ELEMENTS:
        raise ContractViolation(
            "INVALID_PARAMETER",
            "serialized packing exceeds the declared bound",
        )


def _planned_blocks(lengths: Sequence[int], block_length: int) -> int:
    """Count flushed blocks from sequence lengths without allocating masks."""
    blocks = 0
    filled = 0
    for length in lengths:
        if filled > 0 and filled + length > block_length:
            blocks += 1
            filled = 0
        filled += length
        if filled == block_length:
            blocks += 1
            filled = 0
    if filled:
        blocks += 1
    return blocks


def _work(token_count: int, block_length: int) -> int:
    return token_count * block_length


def _serialized_elements(
    sequences: Sequence[Sequence[int]],
    block_length: int,
    block_count: int,
) -> int:
    geometric = block_count * (4 * block_length + block_length * block_length)
    return geometric + sum(token for sequence in sequences for token in sequence)


def _pack(experiment: ExperimentDescriptor, resolved: Mapping[str, Any]) -> PackedCausalResult:
    sequences = restore_sequences(resolved["token_ids"], resolved["sequence_lengths"])
    block_length = resolved["block_length"]
    pad_id = resolved["pad_id"]
    placed = _place(sequences, block_length, pad_id)
    blocks = tuple(_finish(block, block_length) for block in placed)
    real_tokens = sum(len(sequence) for sequence in sequences)
    padding_slots = len(blocks) * block_length - real_tokens
    valid_targets = sum(len(sequence) - 1 for sequence in sequences)
    return PackedCausalResult(
        sequences=sequences,
        block_length=block_length,
        pad_id=pad_id,
        blocks=blocks,
        real_tokens=real_tokens,
        padding_slots=padding_slots,
        valid_targets=valid_targets,
        assumptions=_assumptions(experiment.assumptions),
        outputs=_outputs(blocks, real_tokens, padding_slots, valid_targets),
    )


def _sequences_from_parts(
    token_ids: object,
    lengths: object,
    block_length: int,
) -> tuple[tuple[int, ...], ...]:
    if isinstance(token_ids, (str, bytes)) or not isinstance(token_ids, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "token_ids requires a list")
    if isinstance(lengths, (str, bytes)) or not isinstance(lengths, (list, tuple)):
        raise ContractViolation("INVALID_PARAMETER", "sequence_lengths requires a list")
    tokens: list[int] = []
    for token in token_ids:
        if type(token) is not int:
            raise ContractViolation("INVALID_PARAMETER", "token ids must be integers")
        if token < 0:
            raise ContractViolation("INVALID_PARAMETER", "token ids must be nonnegative")
        tokens.append(token)
    parsed_lengths: list[int] = []
    for length in lengths:
        if type(length) is not int:
            raise ContractViolation("INVALID_PARAMETER", "sequence_lengths must be integers")
        if length <= 0:
            raise ContractViolation("INVALID_PARAMETER", "sequences must be nonempty")
        if length > block_length:
            raise ContractViolation("INVALID_PARAMETER", "sequences exceed block length")
        parsed_lengths.append(length)
    if sum(parsed_lengths) != len(tokens):
        raise ContractViolation(
            "INVALID_PARAMETER",
            "token_ids does not match the supplied sequences",
        )
    return restore_sequences(tokens, parsed_lengths)


def restore_sequences(token_ids: Sequence[int], lengths: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    sequences: list[tuple[int, ...]] = []
    cursor = 0
    for length in lengths:
        sequences.append(tuple(token_ids[cursor : cursor + length]))
        cursor += length
    return tuple(sequences)


def _place(
    sequences: Sequence[Sequence[int]],
    block_length: int,
    pad_id: int,
) -> tuple[list[tuple[int, int, int]], ...]:
    placed: list[list[tuple[int, int, int]]] = []
    current: list[tuple[int, int, int]] = []
    segment = 0

    def flush() -> None:
        nonlocal current, segment
        if not current:
            return
        while len(current) < block_length:
            current.append((pad_id, 0, _PAD_SEGMENT))
        placed.append(current)
        current = []
        segment = 0

    for sequence in sequences:
        if current and len(current) + len(sequence) > block_length:
            flush()
        for position, token in enumerate(sequence):
            current.append((token, position, segment))
        segment += 1
        if len(current) == block_length:
            flush()
    flush()
    return tuple(placed)


def _finish(placed: Sequence[tuple[int, int, int]], block_length: int) -> PackedBlock:
    input_ids = tuple(token for token, _position, _segment in placed)
    position_ids = tuple(position for _token, position, _segment in placed)
    segment_ids = tuple(segment for _token, _position, segment in placed)
    labels = _labels(input_ids, segment_ids)
    return PackedBlock(
        input_ids=input_ids,
        position_ids=position_ids,
        segment_ids=segment_ids,
        labels=labels,
        mask=_masks(segment_ids, block_length),
    )


def _labels(input_ids: Sequence[int], segment_ids: Sequence[int]) -> tuple[int, ...]:
    labels: list[int] = []
    for index, segment in enumerate(segment_ids):
        nxt = index + 1
        if nxt < len(segment_ids) and segment >= 0 and segment == segment_ids[nxt]:
            labels.append(input_ids[nxt])
        else:
            labels.append(_IGNORED_LABEL)
    return tuple(labels)


def _masks(segment_ids: Sequence[int], block_length: int) -> tuple[tuple[int, ...], ...]:
    rows: list[tuple[int, ...]] = []
    for query in range(block_length):
        query_segment = segment_ids[query]
        row: list[int] = []
        for key in range(block_length):
            if query_segment < 0:
                row.append(1 if query == key else 0)
            elif key <= query and segment_ids[key] == query_segment:
                row.append(1)
            else:
                row.append(0)
        rows.append(tuple(row))
    return tuple(rows)


def _outputs(
    blocks: Sequence[PackedBlock],
    real_tokens: int,
    padding_slots: int,
    valid_targets: int,
) -> tuple[OutputValue, ...]:
    token_rows = tuple(
        tuple(
            ScalarValue(state="finite", value=value, unit=None)
            for value in (block_index, offset, token, position, segment, label)
        )
        for block_index, block in enumerate(blocks)
        for offset, (token, position, segment, label) in enumerate(
            zip(block.input_ids, block.position_ids, block.segment_ids, block.labels, strict=True)
        )
    )
    mask_rows = tuple(
        tuple(
            ScalarValue(state="finite", value=value, unit=None)
            for value in (block_index, query, key, bit)
        )
        for block_index, block in enumerate(blocks)
        for query, row in enumerate(block.mask)
        for key, bit in enumerate(row)
    )
    return (
        _table(
            "packed_tokens",
            ("block_index", "offset", "input_id", "position_id", "segment_id", "label"),
            ("int", "int", "int", "int", "int", "int"),
            token_rows,
        ),
        _table(
            "attention_mask",
            ("block_index", "query", "key", "permitted"),
            ("int", "int", "int", "int"),
            mask_rows,
        ),
        _count("real_tokens", real_tokens),
        _count("padding_slots", padding_slots),
        _count("valid_targets", valid_targets),
        _count("block_count", len(blocks)),
    )


def _assumptions(declared: tuple[str, ...]) -> tuple[str, ...]:
    recorded = list(declared)
    for assumption in _RECORDED_ASSUMPTIONS:
        if assumption not in recorded:
            recorded.append(assumption)
    return tuple(recorded)
