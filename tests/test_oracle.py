import pytest

from src.phoenixFs.blockarena.oracle import reassemble_from_slots


def test_reassemble_from_slots_follows_logical_order_and_trims_padding():
    arena = [
        bytes(4),
        b"IJ\x00\x00",
        b"ABCD",
        bytes(4),
        bytes(4),
        b"EFGH",
    ]

    result = reassemble_from_slots(
        arena_block=arena,
        slot_orders=[2, 5, 1],
        source_size=10,
    )

    assert result == b"ABCDEFGHIJ"


def test_reassemble_from_slots_keeps_exact_block_multiple():
    arena = [b"ABCD", bytes(4), b"EFGH"]

    result = reassemble_from_slots(
        arena_block=arena,
        slot_orders=[0, 2],
        source_size=8,
    )

    assert result == b"ABCDEFGH"


def test_reassemble_from_slots_handles_one_partial_block():
    result = reassemble_from_slots(
        arena_block=[b"AB\x00\x00"],
        slot_orders=[0],
        source_size=2,
    )

    assert result == b"AB"


def test_reassemble_from_slots_does_not_modify_inputs():
    arena = [b"ABCD", b"EF\x00\x00"]
    slot_orders = [0, 1]
    original_arena = arena.copy()
    original_slot_orders = slot_orders.copy()

    reassemble_from_slots(
        arena_block=arena,
        slot_orders=slot_orders,
        source_size=6,
    )

    assert arena == original_arena
    assert slot_orders == original_slot_orders


def test_reassemble_from_slots_rejects_empty_arena():
    with pytest.raises(ValueError):
        reassemble_from_slots(
            arena_block=[],
            slot_orders=[0],
            source_size=1,
        )


def test_reassemble_from_slots_rejects_empty_slot_order():
    with pytest.raises(ValueError):
        reassemble_from_slots(
            arena_block=[bytes(4)],
            slot_orders=[],
            source_size=1,
        )


@pytest.mark.parametrize("source_size", [0, -1, -10])
def test_reassemble_from_slots_rejects_non_positive_source_size(source_size):
    with pytest.raises(ValueError):
        reassemble_from_slots(
            arena_block=[bytes(4)],
            slot_orders=[0],
            source_size=source_size,
        )


def test_reassemble_from_slots_rejects_zero_sized_arena_blocks():
    with pytest.raises(ValueError):
        reassemble_from_slots(
            arena_block=[b""],
            slot_orders=[0],
            source_size=1,
        )


def test_reassemble_from_slots_rejects_inconsistent_arena_block_sizes():
    with pytest.raises(ValueError):
        reassemble_from_slots(
            arena_block=[b"ABCD", b"EFG"],
            slot_orders=[0, 1],
            source_size=8,
        )


@pytest.mark.parametrize("slot_orders", [[0, 1], [0, 1, 2, 3]])
def test_reassemble_from_slots_rejects_wrong_slot_count(slot_orders):
    with pytest.raises(ValueError):
        reassemble_from_slots(
            arena_block=[bytes(4)] * 4,
            slot_orders=slot_orders,
            source_size=10,
        )


def test_reassemble_from_slots_rejects_repeated_slots():
    with pytest.raises(ValueError):
        reassemble_from_slots(
            arena_block=[bytes(4)] * 3,
            slot_orders=[0, 1, 1],
            source_size=10,
        )


@pytest.mark.parametrize("invalid_slot", [-1, 3])
def test_reassemble_from_slots_rejects_out_of_bounds_slots(invalid_slot):
    with pytest.raises(ValueError):
        reassemble_from_slots(
            arena_block=[bytes(4)] * 3,
            slot_orders=[0, 1, invalid_slot],
            source_size=10,
        )
