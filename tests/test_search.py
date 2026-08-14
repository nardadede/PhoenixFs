import pytest

from src.phoenixFs.blockarena.builder import pad_block
from src.phoenixFs.blockarena.fragmenter import split_into_blocks
from src.phoenixFs.jpeg.markers import EOI, SOI
from src.phoenixFs.recovery.candidates import (
    MarkerCandidate,
    find_marker_candidates,
)
from src.phoenixFs.recovery.search import (
    find_parseable_jpeg_candidates,
    is_viable_jpeg_prefix,
    iter_parseable_jpeg_candidates,
    iter_viable_slot_orders,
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


def test_iter_viable_slot_orders_prunes_invalid_middle_slots():
    arena_blocks = _build_shuffled_jpeg_arena()
    soi_candidate = find_marker_candidates(arena_blocks, SOI)[0]
    eoi_candidate = find_marker_candidates(arena_blocks, EOI)[0]

    orders = tuple(
        iter_viable_slot_orders(
            arena_blocks=arena_blocks,
            soi_candidate=soi_candidate,
            eoi_candidate=eoi_candidate,
            max_blocks=3,
        )
    )

    assert orders == ((2, 4), (2, 0, 4))


def test_iter_viable_slot_orders_handles_soi_and_eoi_in_same_slot():
    arena_blocks = [REAL_BASELINE_JPEG]

    orders = tuple(
        iter_viable_slot_orders(
            arena_blocks=arena_blocks,
            soi_candidate=find_marker_candidates(arena_blocks, SOI)[0],
            eoi_candidate=find_marker_candidates(arena_blocks, EOI)[0],
            max_blocks=1,
        )
    )

    assert orders == ((0,),)


def test_iter_viable_slot_orders_returns_empty_when_limit_cannot_fit_eoi():
    arena_blocks = _build_shuffled_jpeg_arena()

    orders = tuple(
        iter_viable_slot_orders(
            arena_blocks=arena_blocks,
            soi_candidate=MarkerCandidate(2, 0),
            eoi_candidate=MarkerCandidate(4, 145),
            max_blocks=1,
        )
    )

    assert orders == ()


@pytest.mark.parametrize(
    ("arena_blocks", "soi_candidate", "eoi_candidate", "max_blocks", "message"),
    [
        ([], MarkerCandidate(0, 0), MarkerCandidate(0, 0), 1, "at least one block"),
        ([b"AAAA"], MarkerCandidate(0, 0), MarkerCandidate(0, 0), 0, "must be positive"),
        ([b"AAAA"], MarkerCandidate(-1, 0), MarkerCandidate(0, 0), 1, "SOI slot"),
        ([b"AAAA"], MarkerCandidate(0, 0), MarkerCandidate(1, 0), 1, "EOI slot"),
    ],
)
def test_iter_viable_slot_orders_rejects_invalid_inputs(
    arena_blocks,
    soi_candidate,
    eoi_candidate,
    max_blocks,
    message,
):
    with pytest.raises(ValueError, match=message):
        tuple(
            iter_viable_slot_orders(
                arena_blocks=arena_blocks,
                soi_candidate=soi_candidate,
                eoi_candidate=eoi_candidate,
                max_blocks=max_blocks,
            )
        )


def test_iter_parseable_jpeg_candidates_yields_recovered_candidate_lazily():
    candidate_iterator = iter_parseable_jpeg_candidates(
        arena_blocks=_build_shuffled_jpeg_arena(),
        max_blocks=3,
    )

    recovered_candidate = next(candidate_iterator)

    assert recovered_candidate.slot_order == (2, 0, 4)
    assert recovered_candidate.jpeg_bytes == REAL_BASELINE_JPEG
    with pytest.raises(StopIteration):
        next(candidate_iterator)


def test_find_parseable_jpeg_candidates_wraps_iterator_results_in_tuple():
    arena_blocks = _build_shuffled_jpeg_arena()

    iterator_results = tuple(
        iter_parseable_jpeg_candidates(
            arena_blocks=arena_blocks,
            max_blocks=3,
        )
    )
    wrapper_results = find_parseable_jpeg_candidates(
        arena_blocks=arena_blocks,
        max_blocks=3,
    )

    assert wrapper_results == iterator_results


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
