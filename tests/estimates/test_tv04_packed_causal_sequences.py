"""Independent checks for greedy packed causal sequences."""

import pytest

from utm_lab.contracts.errors import ContractViolation
from utm_lab.estimates.packed_causal_sequences import _descriptor as descriptor
from utm_lab.estimates.packed_causal_sequences import (
    estimate_packed_causal_sequences,
    resolve_packed_causal_sequences,
)

_MASK = (
    (1, 0, 0, 0, 0, 0, 0, 0),
    (1, 1, 0, 0, 0, 0, 0, 0),
    (1, 1, 1, 0, 0, 0, 0, 0),
    (0, 0, 0, 1, 0, 0, 0, 0),
    (0, 0, 0, 1, 1, 0, 0, 0),
    (0, 0, 0, 0, 0, 1, 0, 0),
    (0, 0, 0, 0, 0, 0, 1, 0),
    (0, 0, 0, 0, 0, 0, 0, 1),
)


def test_tv04_primary_fixture_mask_and_counts() -> None:
    result = estimate_packed_causal_sequences(
        {"sequences": [[1, 2, 3], [4, 5], [6]], "block_length": 8, "pad_id": 0}
    )
    assert len(result.blocks) == 1
    block = result.blocks[0]
    assert block.input_ids == (1, 2, 3, 4, 5, 6, 0, 0)
    assert block.position_ids == (0, 1, 2, 0, 1, 0, 0, 0)
    assert block.segment_ids == (0, 0, 0, 1, 1, 2, -1, -1)
    assert block.labels == (2, 3, -100, 5, -100, -100, -100, -100)
    assert block.mask == _MASK
    assert result.real_tokens == 6
    assert result.padding_slots == 2
    assert result.valid_targets == 3
    assert result.real_tokens + result.padding_slots == len(result.blocks) * 8
    for query, row in enumerate(block.mask):
        for key, bit in enumerate(row):
            assert bit in {0, 1}
            if key > query:
                assert bit == 0
    assert block.mask[0][3] == 0
    assert block.mask[6] == (0, 0, 0, 0, 0, 0, 1, 0)


def test_tv04_overflow_flush_exact_fill_and_resets() -> None:
    result = estimate_packed_causal_sequences(
        {"sequences": [[1, 2, 3], [4, 5], [6, 7]], "block_length": 4}
    )
    assert [block.input_ids for block in result.blocks] == [(1, 2, 3, 0), (4, 5, 6, 7)]
    assert result.blocks[0].position_ids == (0, 1, 2, 0)
    assert result.blocks[0].segment_ids == (0, 0, 0, -1)
    assert result.blocks[1].position_ids == (0, 1, 0, 1)
    assert result.blocks[1].segment_ids == (0, 0, 1, 1)
    assert result.blocks[1].labels == (5, -100, 7, -100)
    assert result.real_tokens == 7
    assert result.padding_slots == 1
    assert result.valid_targets == 4


def test_tv04_singleton_pad_identity_and_empty_outer_list() -> None:
    singleton = estimate_packed_causal_sequences({"sequences": [[9]], "block_length": 2})
    assert singleton.blocks[0].input_ids == (9, 0)
    assert singleton.real_tokens == 1
    assert singleton.valid_targets == 0
    assert singleton.padding_slots == 1
    same_id = estimate_packed_causal_sequences(
        {"sequences": [[7, 0], [0]], "block_length": 4, "pad_id": 0}
    )
    block = same_id.blocks[0]
    assert block.input_ids == (7, 0, 0, 0)
    assert block.segment_ids == (0, 0, 1, -1)
    assert block.labels == (0, -100, -100, -100)
    assert block.mask[1] == (1, 1, 0, 0)
    assert block.mask[2] == (0, 0, 1, 0)
    assert block.mask[3] == (0, 0, 0, 1)
    empty = estimate_packed_causal_sequences({"sequences": [], "block_length": 4})
    assert empty.blocks == ()
    assert (empty.real_tokens, empty.padding_slots, empty.valid_targets) == (0, 0, 0)


def test_tv04_rejects_malformed_values_before_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("mask materialization must not run")

    monkeypatch.setattr("utm_lab.estimates.packed_causal_sequences._masks", fail)
    experiment = descriptor()
    cases = [
        ({"sequences": [[1]], "block_length": True}, "block_length requires an int"),
        ({"sequences": [[1]], "block_length": 0}, "block_length must be positive"),
        ({"sequences": [[1]], "block_length": 1, "pad_id": True}, "pad_id requires an int"),
        ({"sequences": [[1]], "block_length": 1, "pad_id": -1}, "pad_id must be nonnegative"),
        ({"sequences": None, "block_length": 1}, "sequences rejects explicit null"),
        ({"block_length": 1}, "sequences is required"),
        ({"sequences": "12", "block_length": 1}, "sequences requires a list"),
        ({"sequences": [None], "block_length": 1}, "sequences rejects explicit null"),
        ({"sequences": [[]], "block_length": 4}, "sequences must be nonempty"),
        ({"sequences": [[1, 2, 3]], "block_length": 2}, "sequences exceed block length"),
        ({"sequences": [[1.0]], "block_length": 1}, "token ids must be integers"),
        ({"sequences": [[-1]], "block_length": 1}, "token ids must be nonnegative"),
    ]
    for payload, message in cases:
        with pytest.raises(ContractViolation, match=message):
            resolve_packed_causal_sequences(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_packed_causal_sequences(payload)


def test_tv04_accepts_and_rejects_declared_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("mask materialization must not run")

    monkeypatch.setattr("utm_lab.estimates.packed_causal_sequences._masks", fail)
    experiment = descriptor()
    admitted = [
        {"sequences": [[1]] * 8, "block_length": 4},
        {"sequences": [[32]], "block_length": 1},
        {"sequences": [[1, 2, 3, 4]] * 3, "block_length": 4},
        {"sequences": [[1, 2, 3], [4, 5], [6]], "block_length": 8},
        {"sequences": [[1]] * 6, "block_length": 1},
        {"sequences": [[32] * 5], "block_length": 8},
        {"sequences": [], "block_length": 4},
    ]
    for payload in admitted:
        resolve_packed_causal_sequences(experiment, payload)
    rejected = [
        ({"sequences": [[1]] * 9, "block_length": 4}, "sequence count exceeds"),
        ({"sequences": [[33]], "block_length": 1}, "token ids exceed"),
        ({"sequences": [[1]], "block_length": 1, "pad_id": 33}, "pad id exceeds"),
        ({"sequences": [[1, 2, 3, 4]] * 4, "block_length": 4}, "input tokens exceed"),
        ({"sequences": [[1]], "block_length": 9}, "block length exceeds"),
        ({"sequences": [[1]] * 7, "block_length": 1}, "block count exceeds"),
        ({"sequences": [[1, 2, 3, 4, 5], [6, 7, 8, 9, 1]], "block_length": 8}, "mask cells exceed"),
        ({"sequences": [[1] * 7], "block_length": 8}, "packing work exceeds"),
        ({"sequences": [[32] * 6], "block_length": 8}, "serialized packing exceeds"),
    ]
    for payload, message in rejected:
        with pytest.raises(ContractViolation, match=message):
            resolve_packed_causal_sequences(experiment, payload)
        with pytest.raises(ContractViolation, match=message):
            estimate_packed_causal_sequences(payload)
