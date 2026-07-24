import pytest

from src.phoenixFs.blockarena.fragmenter import (
    group_into_extents,
    split_into_blocks,
)


def test_split_into_blocks_preserves_order_and_partial_last_block():
    data = b"ABCDEFGHIJ"

    blocks = split_into_blocks(data, 4)

    assert blocks == [b"ABCD", b"EFGH", b"IJ"]


def test_split_into_blocks_handles_exact_division():
    data = b"ABCDEFGH"

    blocks = split_into_blocks(data, 4)

    assert blocks == [b"ABCD", b"EFGH"]


def test_split_into_blocks_uses_default_block_size():
    data = bytes(range(256)) * 16 + b"X"

    blocks = split_into_blocks(data)

    assert len(blocks) == 2
    assert len(blocks[0]) == 4096
    assert blocks[1] == b"X"


def test_split_into_blocks_returns_empty_list_for_empty_data():
    assert split_into_blocks(b"", 4) == []


@pytest.mark.parametrize("block_size", [0, -1, -4096])
def test_split_into_blocks_rejects_non_positive_block_size(block_size):
    with pytest.raises(ValueError):
        split_into_blocks(b"ABC", block_size)


def test_split_blocks_can_be_reassembled_exactly():
    data = bytes(range(256)) * 40 + b"final"

    blocks = split_into_blocks(data, 4096)

    assert b"".join(blocks) == data


def test_group_into_extents_preserves_block_order():
    blocks = [b"B0", b"B1", b"B2", b"B3", b"B4"]

    extents = group_into_extents(blocks, [2, 2, 1])

    assert extents == [
        [b"B0", b"B1"],
        [b"B2", b"B3"],
        [b"B4"],
    ]


def test_group_into_extents_handles_empty_inputs():
    assert group_into_extents([], []) == []


@pytest.mark.parametrize("extent_sizes", [[0, 2], [-1, 3]])
def test_group_into_extents_rejects_non_positive_sizes(extent_sizes):
    blocks = [b"B0", b"B1"]

    with pytest.raises(ValueError):
        group_into_extents(blocks, extent_sizes)


@pytest.mark.parametrize("extent_sizes", [[1], [1, 1, 1]])
def test_group_into_extents_rejects_size_total_mismatch(extent_sizes):
    blocks = [b"B0", b"B1"]

    with pytest.raises(ValueError):
        group_into_extents(blocks, extent_sizes)


def test_group_into_extents_does_not_modify_input_blocks():
    blocks = [b"B0", b"B1", b"B2"]
    original_blocks = blocks.copy()

    group_into_extents(blocks, [2, 1])

    assert blocks == original_blocks
