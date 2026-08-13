import pytest

from src.phoenixFs.blockarena.builder import pad_block
from src.phoenixFs.blockarena.fragmenter import split_into_blocks
from src.phoenixFs.recovery.search import (
    find_parseable_jpeg_candidates,
    is_viable_jpeg_prefix,
    iter_candidate_slot_orders,
)
from tests.jpeg_samples import REAL_BASELINE_JPEG


def _build_shuffled_jpeg_arena():
    block_size = 256
    jpeg_blocks = split_into_blocks(REAL_BASELINE_JPEG, block_size)

    return [
        jpeg_blocks[1],
        b"JUNK" * 64,
        jpeg_blocks[0],
        b"NOPE" * 64,
        pad_block(jpeg_blocks[2], block_size),
    ]


def test_is_viable_jpeg_prefix_accepts_soi_only():
    assert is_viable_jpeg_prefix(bytes.fromhex("FF D8")) is True


def test_is_viable_jpeg_prefix_accepts_complete_real_jpeg():
    assert is_viable_jpeg_prefix(REAL_BASELINE_JPEG) is True


def test_is_viable_jpeg_prefix_accepts_real_jpeg_without_eoi():
    assert REAL_BASELINE_JPEG.endswith(bytes.fromhex("FF D9"))
    assert is_viable_jpeg_prefix(REAL_BASELINE_JPEG[:-2]) is True


def test_is_viable_jpeg_prefix_rejects_invalid_bytes_after_soi():
    assert is_viable_jpeg_prefix(bytes.fromhex("FF D8 11 22")) is False


def test_is_viable_jpeg_prefix_rejects_soi_followed_by_eoi():
    assert is_viable_jpeg_prefix(bytes.fromhex("FF D8 FF D9")) is False


def test_is_viable_jpeg_prefix_rejects_empty_data():
    assert is_viable_jpeg_prefix(b"") is False


def test_iter_candidate_slot_orders_keeps_endpoints_and_permutes_middle_slots():
    assert tuple(
        iter_candidate_slot_orders(
            block_count=4,
            soi_slot=0,
            eoi_slot=3,
            max_blocks=3,
        )
    ) == (
        (0, 3),
        (0, 1, 3),
        (0, 2, 3),
    )


def test_iter_candidate_slot_orders_supports_same_slot_markers():
    assert tuple(
        iter_candidate_slot_orders(
            block_count=3,
            soi_slot=1,
            eoi_slot=1,
            max_blocks=3,
        )
    ) == ((1,),)


def test_iter_candidate_slot_orders_clamps_maximum_to_arena_size():
    orders = tuple(
        iter_candidate_slot_orders(
            block_count=3,
            soi_slot=0,
            eoi_slot=2,
            max_blocks=10,
        )
    )

    assert orders == ((0, 2), (0, 1, 2))


@pytest.mark.parametrize(
    ("block_count", "soi_slot", "eoi_slot", "max_blocks"),
    [
        (0, 0, 0, 1),
        (3, 0, 2, 0),
        (3, -1, 2, 3),
        (3, 0, 3, 3),
    ],
)
def test_iter_candidate_slot_orders_rejects_invalid_inputs(
    block_count,
    soi_slot,
    eoi_slot,
    max_blocks,
):
    with pytest.raises(ValueError):
        tuple(
            iter_candidate_slot_orders(
                block_count=block_count,
                soi_slot=soi_slot,
                eoi_slot=eoi_slot,
                max_blocks=max_blocks,
            )
        )


def test_find_parseable_jpeg_candidates_recovers_shuffled_fragmented_jpeg():
    arena_blocks = _build_shuffled_jpeg_arena()

    results = find_parseable_jpeg_candidates(
        arena_blocks=arena_blocks,
        max_blocks=3,
    )

    assert len(results) == 1
    assert results[0].slot_order == (2, 0, 4)
    assert results[0].jpeg_bytes == REAL_BASELINE_JPEG
    assert (results[0].jpeg_info.width, results[0].jpeg_info.height) == (8, 8)


def test_find_parseable_jpeg_candidates_returns_empty_without_markers():
    arena_blocks = [b"AAAAAAAA", b"BBBBBBBB"]

    assert find_parseable_jpeg_candidates(arena_blocks, max_blocks=2) == ()


def test_find_parseable_jpeg_candidates_rejects_marker_only_data():
    arena_blocks = [bytes.fromhex("FF D8 11 22 33 44 FF D9")]

    assert find_parseable_jpeg_candidates(arena_blocks, max_blocks=1) == ()


def test_find_parseable_jpeg_candidates_respects_max_blocks_limit():
    arena_blocks = _build_shuffled_jpeg_arena()

    assert find_parseable_jpeg_candidates(arena_blocks, max_blocks=2) == ()


@pytest.mark.parametrize("max_blocks", [0, -1])
def test_find_parseable_jpeg_candidates_rejects_nonpositive_max_blocks(
    max_blocks,
):
    with pytest.raises(ValueError, match="Maximum block count must be positive"):
        find_parseable_jpeg_candidates(
            arena_blocks=[REAL_BASELINE_JPEG],
            max_blocks=max_blocks,
        )


def test_find_parseable_jpeg_candidates_recovers_single_block_jpeg():
    results = find_parseable_jpeg_candidates(
        arena_blocks=[REAL_BASELINE_JPEG],
        max_blocks=1,
    )

    assert len(results) == 1
    assert results[0].slot_order == (0,)
    assert results[0].jpeg_bytes == REAL_BASELINE_JPEG


def test_find_parseable_jpeg_candidates_rejects_bytes_after_first_eoi():
    data_with_second_eoi = REAL_BASELINE_JPEG + b"JUNK" + bytes.fromhex("FF D9")
    assert data_with_second_eoi.count(bytes.fromhex("FF D9")) == 2

    results = find_parseable_jpeg_candidates(
        arena_blocks=[data_with_second_eoi],
        max_blocks=1,
    )

    assert len(results) == 1
    assert results[0].jpeg_bytes == REAL_BASELINE_JPEG
