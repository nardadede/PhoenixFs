import pytest

from src.phoenixFs.recovery.candidates import (
    MarkerCandidate,
    find_marker_candidates,
)


def test_marker_candidate_is_immutable():
    candidate = MarkerCandidate(slot_index=3, byte_offset=17)

    with pytest.raises((AttributeError, TypeError)):
        candidate.byte_offset = 18


def test_find_marker_candidates_returns_all_matches_in_physical_order():
    arena_blocks = [
        bytes.fromhex("AA FF D8 BB FF D8"),
        bytes.fromhex("FF D8 00 00 00 00"),
        bytes.fromhex("FF D9 00 00 00 00"),
    ]

    result = find_marker_candidates(arena_blocks, bytes.fromhex("FF D8"))

    assert result == (
        MarkerCandidate(slot_index=0, byte_offset=1),
        MarkerCandidate(slot_index=0, byte_offset=4),
        MarkerCandidate(slot_index=1, byte_offset=0),
    )


def test_find_marker_candidates_returns_empty_tuple_when_marker_is_absent():
    arena_blocks = [b"AAAA", b"BBBB"]

    assert find_marker_candidates(arena_blocks, bytes.fromhex("FF D8")) == ()


def test_find_marker_candidates_ignores_marker_split_across_blocks():
    arena_blocks = [
        bytes.fromhex("00 00 00 FF"),
        bytes.fromhex("D8 00 00 00"),
    ]

    assert find_marker_candidates(arena_blocks, bytes.fromhex("FF D8")) == ()


def test_find_marker_candidates_finds_overlapping_matches():
    arena_blocks = [bytes.fromhex("FF FF FF 00")]

    result = find_marker_candidates(arena_blocks, bytes.fromhex("FF FF"))

    assert result == (
        MarkerCandidate(slot_index=0, byte_offset=0),
        MarkerCandidate(slot_index=0, byte_offset=1),
    )


def test_find_marker_candidates_rejects_empty_arena():
    with pytest.raises(ValueError, match="at least one block"):
        find_marker_candidates([], bytes.fromhex("FF D8"))


@pytest.mark.parametrize(
    "marker",
    [b"", bytes.fromhex("FF"), bytes.fromhex("FF D8 00")],
)
def test_find_marker_candidates_rejects_marker_without_two_bytes(marker):
    with pytest.raises(ValueError, match="exactly two bytes"):
        find_marker_candidates([b"AAAA"], marker)


def test_find_marker_candidates_rejects_marker_without_ff_prefix():
    with pytest.raises(ValueError, match="start with 0xFF"):
        find_marker_candidates([b"AAAA"], bytes.fromhex("00 D8"))


def test_find_marker_candidates_rejects_zero_block_size():
    with pytest.raises(ValueError, match="size must be positive"):
        find_marker_candidates([b"", b""], bytes.fromhex("FF D8"))


def test_find_marker_candidates_rejects_inconsistent_block_sizes():
    with pytest.raises(ValueError, match="same size"):
        find_marker_candidates(
            [b"AAAA", b"BBBBB"],
            bytes.fromhex("FF D8"),
        )
