import pytest

from src.phoenixFs.blockarena.builder import (
    create_empty_arena,
    fill_free_slots,
    pad_block,
    place_extent,
)


def test_create_empty_arena_has_requested_shape():
    arena = create_empty_arena(block_count=3, block_size=4)

    assert arena == [
        b"\x00\x00\x00\x00",
        b"\x00\x00\x00\x00",
        b"\x00\x00\x00\x00",
    ]


def test_create_empty_arena_uses_default_block_size():
    arena = create_empty_arena(block_count=2)

    assert len(arena) == 2
    assert all(len(block) == 4096 for block in arena)
    assert all(block == bytes(4096) for block in arena)


def test_create_empty_arena_contains_bytes_blocks():
    arena = create_empty_arena(block_count=2, block_size=4)

    assert all(isinstance(block, bytes) for block in arena)


@pytest.mark.parametrize("block_count", [0, -1, -10])
def test_create_empty_arena_rejects_non_positive_block_count(block_count):
    with pytest.raises(ValueError):
        create_empty_arena(block_count=block_count, block_size=4)


@pytest.mark.parametrize("block_size", [0, -1, -4096])
def test_create_empty_arena_rejects_non_positive_block_size(block_size):
    with pytest.raises(ValueError):
        create_empty_arena(block_count=2, block_size=block_size)


def test_pad_block_appends_zero_bytes():
    assert pad_block(b"ABC", 5) == b"ABC\x00\x00"


def test_pad_block_leaves_exact_size_block_unchanged():
    assert pad_block(b"ABCD", 4) == b"ABCD"


def test_pad_block_pads_empty_block():
    assert pad_block(b"", 4) == b"\x00\x00\x00\x00"


def test_pad_block_rejects_oversized_block():
    with pytest.raises(ValueError):
        pad_block(b"ABCDE", 4)


@pytest.mark.parametrize("block_size", [0, -1, -4096])
def test_pad_block_rejects_non_positive_block_size(block_size):
    with pytest.raises(ValueError):
        pad_block(b"ABC", block_size)


def test_place_extent_writes_blocks_to_consecutive_slots():
    arena = create_empty_arena(block_count=6, block_size=4)

    result = place_extent(
        arena_block=arena,
        extent_block=[b"ABCD", b"EFGH"],
        start_slot=2,
    )

    assert result is None
    assert arena == [
        bytes(4),
        bytes(4),
        b"ABCD",
        b"EFGH",
        bytes(4),
        bytes(4),
    ]


def test_place_extent_pads_only_the_final_short_block():
    arena = create_empty_arena(block_count=4, block_size=4)

    place_extent(
        arena_block=arena,
        extent_block=[b"ABCD", b"EF"],
        start_slot=1,
    )

    assert arena == [bytes(4), b"ABCD", b"EF\x00\x00", bytes(4)]


def test_place_extent_handles_single_short_block():
    arena = create_empty_arena(block_count=3, block_size=4)

    place_extent(
        arena_block=arena,
        extent_block=[b"XY"],
        start_slot=2,
    )

    assert arena == [bytes(4), bytes(4), b"XY\x00\x00"]


def test_place_extent_does_not_modify_the_input_extent():
    arena = create_empty_arena(block_count=3, block_size=4)
    extent = [b"ABCD", b"EF"]
    original_extent = extent.copy()

    place_extent(arena_block=arena, extent_block=extent, start_slot=0)

    assert extent == original_extent


def test_place_extent_rejects_empty_arena():
    with pytest.raises(ValueError):
        place_extent(arena_block=[], extent_block=[b"ABCD"], start_slot=0)


def test_place_extent_rejects_empty_extent():
    arena = create_empty_arena(block_count=2, block_size=4)

    with pytest.raises(ValueError):
        place_extent(arena_block=arena, extent_block=[], start_slot=0)


def test_place_extent_rejects_negative_start_slot():
    arena = create_empty_arena(block_count=2, block_size=4)

    with pytest.raises(ValueError):
        place_extent(
            arena_block=arena,
            extent_block=[b"ABCD"],
            start_slot=-1,
        )


def test_place_extent_rejects_extent_that_does_not_fit():
    arena = create_empty_arena(block_count=2, block_size=4)

    with pytest.raises(ValueError):
        place_extent(
            arena_block=arena,
            extent_block=[b"ABCD", b"EF"],
            start_slot=1,
        )


def test_place_extent_rejects_zero_sized_arena_blocks():
    with pytest.raises(ValueError):
        place_extent(
            arena_block=[b"", b""],
            extent_block=[b""],
            start_slot=0,
        )


def test_place_extent_rejects_inconsistent_arena_block_sizes():
    with pytest.raises(ValueError):
        place_extent(
            arena_block=[bytes(4), bytes(3)],
            extent_block=[b"AB"],
            start_slot=0,
        )


def test_place_extent_rejects_short_non_final_block():
    arena = create_empty_arena(block_count=3, block_size=4)

    with pytest.raises(ValueError):
        place_extent(
            arena_block=arena,
            extent_block=[b"AB", b"CD"],
            start_slot=0,
        )


def test_place_extent_rejects_oversized_final_block_without_modifying_arena():
    arena = create_empty_arena(block_count=3, block_size=4)
    original_arena = arena.copy()

    with pytest.raises(ValueError):
        place_extent(
            arena_block=arena,
            extent_block=[b"ABCD", b"12345"],
            start_slot=0,
        )

    assert arena == original_arena


def test_fill_free_slots_places_distractors_in_physical_order():
    arena = [bytes(4), bytes(4), b"ABCD", b"EFGH", bytes(4), b"IJ\x00\x00"]

    result = fill_free_slots(
        arena_block=arena,
        occupied_slots=[2, 3, 5],
        distractor_blocks=[b"ZIP!", b"PNG!", b"RNDM"],
    )

    assert result is None
    assert arena == [
        b"ZIP!",
        b"PNG!",
        b"ABCD",
        b"EFGH",
        b"RNDM",
        b"IJ\x00\x00",
    ]


def test_fill_free_slots_handles_arena_with_no_free_slots():
    arena = [b"ABCD", b"EFGH"]

    fill_free_slots(
        arena_block=arena,
        occupied_slots=[0, 1],
        distractor_blocks=[],
    )

    assert arena == [b"ABCD", b"EFGH"]


def test_fill_free_slots_handles_arena_with_no_occupied_slots():
    arena = [bytes(4), bytes(4)]

    fill_free_slots(
        arena_block=arena,
        occupied_slots=[],
        distractor_blocks=[b"ZIP!", b"PNG!"],
    )

    assert arena == [b"ZIP!", b"PNG!"]


def test_fill_free_slots_does_not_modify_input_metadata():
    arena = [bytes(4), b"ABCD", bytes(4)]
    occupied_slots = [1]
    distractor_blocks = [b"ZIP!", b"PNG!"]
    original_occupied_slots = occupied_slots.copy()
    original_distractor_blocks = distractor_blocks.copy()

    fill_free_slots(arena, occupied_slots, distractor_blocks)

    assert occupied_slots == original_occupied_slots
    assert distractor_blocks == original_distractor_blocks


def test_fill_free_slots_rejects_empty_arena():
    with pytest.raises(ValueError):
        fill_free_slots([], [], [])


def test_fill_free_slots_rejects_zero_sized_arena_blocks():
    with pytest.raises(ValueError):
        fill_free_slots([b""], [0], [])


def test_fill_free_slots_rejects_inconsistent_arena_block_sizes():
    with pytest.raises(ValueError):
        fill_free_slots(
            arena_block=[bytes(4), bytes(3)],
            occupied_slots=[0],
            distractor_blocks=[b"ZIP!"],
        )


@pytest.mark.parametrize("occupied_slots", [[-1], [2]])
def test_fill_free_slots_rejects_out_of_bounds_occupied_slots(occupied_slots):
    with pytest.raises(ValueError):
        fill_free_slots(
            arena_block=[bytes(4), bytes(4)],
            occupied_slots=occupied_slots,
            distractor_blocks=[b"ZIP!"],
        )


def test_fill_free_slots_rejects_repeated_occupied_slots():
    with pytest.raises(ValueError):
        fill_free_slots(
            arena_block=[bytes(4)] * 3,
            occupied_slots=[1, 1],
            distractor_blocks=[b"ZIP!"],
        )


@pytest.mark.parametrize(
    "distractor_blocks",
    [
        [b"ZIP!"],
        [b"ZIP!", b"PNG!", b"RNDM"],
    ],
)
def test_fill_free_slots_rejects_wrong_distractor_count(distractor_blocks):
    with pytest.raises(ValueError):
        fill_free_slots(
            arena_block=[bytes(4)] * 3,
            occupied_slots=[1],
            distractor_blocks=distractor_blocks,
        )


def test_fill_free_slots_rejects_inconsistent_distractor_size():
    arena = [bytes(4), b"ABCD"]
    original_arena = arena.copy()

    with pytest.raises(ValueError):
        fill_free_slots(
            arena_block=arena,
            occupied_slots=[1],
            distractor_blocks=[b"BAD"],
        )

    assert arena == original_arena
