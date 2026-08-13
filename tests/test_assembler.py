import pytest

from src.phoenixFs.recovery.assembler import (
    assemble_candidate_bytes,
    assemble_candidate_prefix,
)
from src.phoenixFs.recovery.candidates import MarkerCandidate


def test_assemble_candidate_bytes_crops_boundaries_and_keeps_middle_blocks():
    arena_blocks = [
        b"JUNKJUNK",
        bytes.fromhex("AA BB FF D8 11 22 33 44"),
        bytes.fromhex("55 66 77 88 99 AA BB CC"),
        bytes.fromhex("DD EE FF D9 00 00 00 00"),
    ]

    result = assemble_candidate_bytes(
        arena_blocks=arena_blocks,
        slot_order=(1, 2, 3),
        soi_candidate=MarkerCandidate(slot_index=1, byte_offset=2),
        eoi_candidate=MarkerCandidate(slot_index=3, byte_offset=2),
    )

    assert result == bytes.fromhex(
        "FF D8 11 22 33 44 "
        "55 66 77 88 99 AA BB CC "
        "DD EE FF D9"
    )


def test_assemble_candidate_bytes_handles_single_slot():
    arena_blocks = [bytes.fromhex("AA BB FF D8 11 22 FF D9 CC DD")]

    result = assemble_candidate_bytes(
        arena_blocks=arena_blocks,
        slot_order=(0,),
        soi_candidate=MarkerCandidate(slot_index=0, byte_offset=2),
        eoi_candidate=MarkerCandidate(slot_index=0, byte_offset=6),
    )

    assert result == bytes.fromhex("FF D8 11 22 FF D9")


def test_assemble_candidate_bytes_rejects_empty_arena():
    with pytest.raises(ValueError, match="at least one block"):
        assemble_candidate_bytes(
            arena_blocks=[],
            slot_order=(0,),
            soi_candidate=MarkerCandidate(0, 0),
            eoi_candidate=MarkerCandidate(0, 2),
        )


def test_assemble_candidate_bytes_rejects_zero_block_size():
    with pytest.raises(ValueError, match="size must be positive"):
        assemble_candidate_bytes(
            arena_blocks=[b""],
            slot_order=(0,),
            soi_candidate=MarkerCandidate(0, 0),
            eoi_candidate=MarkerCandidate(0, 0),
        )


def test_assemble_candidate_bytes_rejects_inconsistent_block_sizes():
    with pytest.raises(ValueError, match="same size"):
        assemble_candidate_bytes(
            arena_blocks=[b"AAAA", b"BBBBB"],
            slot_order=(0, 1),
            soi_candidate=MarkerCandidate(0, 0),
            eoi_candidate=MarkerCandidate(1, 0),
        )


def test_assemble_candidate_bytes_rejects_empty_slot_order():
    with pytest.raises(ValueError, match="at least one slot"):
        assemble_candidate_bytes(
            arena_blocks=[bytes.fromhex("FF D8 FF D9")],
            slot_order=(),
            soi_candidate=MarkerCandidate(0, 0),
            eoi_candidate=MarkerCandidate(0, 2),
        )


def test_assemble_candidate_bytes_rejects_repeated_slots():
    with pytest.raises(ValueError, match="repeated slots"):
        assemble_candidate_bytes(
            arena_blocks=[bytes.fromhex("FF D8 00 00"), bytes.fromhex("FF D9 00 00")],
            slot_order=(0, 1, 0),
            soi_candidate=MarkerCandidate(0, 0),
            eoi_candidate=MarkerCandidate(0, 0),
        )


@pytest.mark.parametrize("invalid_slot", [-1, 2])
def test_assemble_candidate_bytes_rejects_out_of_bounds_slot(invalid_slot):
    with pytest.raises(ValueError, match="out-of-bounds slot"):
        assemble_candidate_bytes(
            arena_blocks=[bytes.fromhex("FF D8 00 00"), bytes.fromhex("FF D9 00 00")],
            slot_order=(0, invalid_slot),
            soi_candidate=MarkerCandidate(0, 0),
            eoi_candidate=MarkerCandidate(invalid_slot, 0),
        )


def test_assemble_candidate_bytes_requires_soi_in_first_slot():
    arena_blocks = [bytes.fromhex("FF D8 00 00"), bytes.fromhex("FF D9 00 00")]

    with pytest.raises(ValueError, match="SOI candidate must belong"):
        assemble_candidate_bytes(
            arena_blocks=arena_blocks,
            slot_order=(0, 1),
            soi_candidate=MarkerCandidate(1, 0),
            eoi_candidate=MarkerCandidate(1, 0),
        )


def test_assemble_candidate_bytes_requires_eoi_in_last_slot():
    arena_blocks = [bytes.fromhex("FF D8 00 00"), bytes.fromhex("FF D9 00 00")]

    with pytest.raises(ValueError, match="EOI candidate must belong"):
        assemble_candidate_bytes(
            arena_blocks=arena_blocks,
            slot_order=(0, 1),
            soi_candidate=MarkerCandidate(0, 0),
            eoi_candidate=MarkerCandidate(0, 0),
        )


@pytest.mark.parametrize("invalid_offset", [-1, 3])
def test_assemble_candidate_bytes_rejects_invalid_soi_offset(invalid_offset):
    arena_blocks = [bytes.fromhex("FF D8 00 00"), bytes.fromhex("FF D9 00 00")]

    with pytest.raises(ValueError, match="SOI candidate offset"):
        assemble_candidate_bytes(
            arena_blocks=arena_blocks,
            slot_order=(0, 1),
            soi_candidate=MarkerCandidate(0, invalid_offset),
            eoi_candidate=MarkerCandidate(1, 0),
        )


@pytest.mark.parametrize("invalid_offset", [-1, 3])
def test_assemble_candidate_bytes_rejects_invalid_eoi_offset(invalid_offset):
    arena_blocks = [bytes.fromhex("FF D8 00 00"), bytes.fromhex("FF D9 00 00")]

    with pytest.raises(ValueError, match="EOI candidate offset"):
        assemble_candidate_bytes(
            arena_blocks=arena_blocks,
            slot_order=(0, 1),
            soi_candidate=MarkerCandidate(0, 0),
            eoi_candidate=MarkerCandidate(1, invalid_offset),
        )


def test_assemble_candidate_bytes_rejects_false_soi_candidate():
    arena_blocks = [bytes.fromhex("00 00 FF D8"), bytes.fromhex("FF D9 00 00")]

    with pytest.raises(ValueError, match="does not point to an SOI"):
        assemble_candidate_bytes(
            arena_blocks=arena_blocks,
            slot_order=(0, 1),
            soi_candidate=MarkerCandidate(0, 0),
            eoi_candidate=MarkerCandidate(1, 0),
        )


def test_assemble_candidate_bytes_rejects_false_eoi_candidate():
    arena_blocks = [bytes.fromhex("FF D8 00 00"), bytes.fromhex("00 00 FF D9")]

    with pytest.raises(ValueError, match="does not point to an EOI"):
        assemble_candidate_bytes(
            arena_blocks=arena_blocks,
            slot_order=(0, 1),
            soi_candidate=MarkerCandidate(0, 0),
            eoi_candidate=MarkerCandidate(1, 0),
        )


def test_assemble_candidate_bytes_rejects_reversed_markers_in_single_slot():
    arena_blocks = [bytes.fromhex("FF D9 00 00 FF D8 00 00")]

    with pytest.raises(ValueError, match="SOI candidate must come before EOI"):
        assemble_candidate_bytes(
            arena_blocks=arena_blocks,
            slot_order=(0,),
            soi_candidate=MarkerCandidate(0, 4),
            eoi_candidate=MarkerCandidate(0, 0),
        )


def test_assemble_candidate_prefix_crops_before_soi_and_keeps_later_blocks():
    arena_blocks = [
        bytes.fromhex("44 55 66 77 88 99"),
        bytes.fromhex("00 00 00 00 00 00"),
        bytes.fromhex("AA FF D8 11 22 33"),
    ]

    result = assemble_candidate_prefix(
        arena_blocks=arena_blocks,
        slot_order=(2, 0),
        soi_candidate=MarkerCandidate(slot_index=2, byte_offset=1),
    )

    assert result == bytes.fromhex(
        "FF D8 11 22 33 "
        "44 55 66 77 88 99"
    )


def test_assemble_candidate_prefix_handles_single_slot():
    result = assemble_candidate_prefix(
        arena_blocks=[bytes.fromhex("AA BB FF D8 11 22 33 44")],
        slot_order=(0,),
        soi_candidate=MarkerCandidate(slot_index=0, byte_offset=2),
    )

    assert result == bytes.fromhex("FF D8 11 22 33 44")


def test_assemble_candidate_prefix_rejects_empty_arena():
    with pytest.raises(ValueError, match="at least one block"):
        assemble_candidate_prefix(
            arena_blocks=[],
            slot_order=(0,),
            soi_candidate=MarkerCandidate(0, 0),
        )


def test_assemble_candidate_prefix_rejects_zero_block_size():
    with pytest.raises(ValueError, match="size must be positive"):
        assemble_candidate_prefix(
            arena_blocks=[b""],
            slot_order=(0,),
            soi_candidate=MarkerCandidate(0, 0),
        )


def test_assemble_candidate_prefix_rejects_inconsistent_block_sizes():
    with pytest.raises(ValueError, match="same size"):
        assemble_candidate_prefix(
            arena_blocks=[bytes.fromhex("FF D8 00 00"), b"AAAAA"],
            slot_order=(0, 1),
            soi_candidate=MarkerCandidate(0, 0),
        )


def test_assemble_candidate_prefix_rejects_empty_slot_order():
    with pytest.raises(ValueError, match="at least one slot"):
        assemble_candidate_prefix(
            arena_blocks=[bytes.fromhex("FF D8 00 00")],
            slot_order=(),
            soi_candidate=MarkerCandidate(0, 0),
        )


def test_assemble_candidate_prefix_rejects_repeated_slots():
    with pytest.raises(ValueError, match="repeated slots"):
        assemble_candidate_prefix(
            arena_blocks=[bytes.fromhex("FF D8 00 00"), b"AAAA"],
            slot_order=(0, 1, 0),
            soi_candidate=MarkerCandidate(0, 0),
        )


@pytest.mark.parametrize("invalid_slot", [-1, 2])
def test_assemble_candidate_prefix_rejects_out_of_bounds_slot(invalid_slot):
    with pytest.raises(ValueError, match="out-of-bounds slot"):
        assemble_candidate_prefix(
            arena_blocks=[bytes.fromhex("FF D8 00 00"), b"AAAA"],
            slot_order=(0, invalid_slot),
            soi_candidate=MarkerCandidate(0, 0),
        )


def test_assemble_candidate_prefix_requires_soi_in_first_slot():
    arena_blocks = [b"AAAA", bytes.fromhex("FF D8 00 00")]

    with pytest.raises(ValueError, match="SOI candidate must belong"):
        assemble_candidate_prefix(
            arena_blocks=arena_blocks,
            slot_order=(0, 1),
            soi_candidate=MarkerCandidate(1, 0),
        )


@pytest.mark.parametrize("invalid_offset", [-1, 3])
def test_assemble_candidate_prefix_rejects_invalid_soi_offset(invalid_offset):
    with pytest.raises(ValueError, match="SOI candidate offset"):
        assemble_candidate_prefix(
            arena_blocks=[bytes.fromhex("FF D8 00 00")],
            slot_order=(0,),
            soi_candidate=MarkerCandidate(0, invalid_offset),
        )


def test_assemble_candidate_prefix_rejects_false_soi_candidate():
    with pytest.raises(ValueError, match="does not point to an SOI"):
        assemble_candidate_prefix(
            arena_blocks=[bytes.fromhex("00 00 FF D8")],
            slot_order=(0,),
            soi_candidate=MarkerCandidate(0, 0),
        )
