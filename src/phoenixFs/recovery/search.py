from collections.abc import Iterator
from dataclasses import dataclass
from itertools import permutations

from ..jpeg.markers import EOI, SOI
from ..jpeg.parser import BaselineJpegInfo, parse_baseline_jpeg
from .assembler import assemble_candidate_bytes
from .candidates import MarkerCandidate, find_marker_candidates


@dataclass(frozen=True, slots=True)
class JpegRecoveryCandidate:
    """Store a parseable JPEG candidate and its proposed slot order."""

    slot_order: tuple[int, ...]
    soi_candidate: MarkerCandidate
    eoi_candidate: MarkerCandidate
    jpeg_bytes: bytes
    jpeg_info: BaselineJpegInfo


def is_viable_jpeg_prefix(data: bytes) -> bool:
    """
    Check whether data is a complete JPEG or a structurally valid JPEG prefix.

    :param data: JPEG bytes beginning at the possible SOI marker.
    :return: True if the JPEG is valid or only incomplete; otherwise False.
    """
    if not data.startswith(SOI):
        return False
    try:
        parse_baseline_jpeg(data, 0)
    except EOFError:
        return True
    except ValueError:
        return False
    return True

def iter_candidate_slot_orders(
    block_count: int,
    soi_slot: int,
    eoi_slot: int,
    max_blocks: int,
) -> Iterator[tuple[int, ...]]:
    """
    Yield bounded, non-repeating slot orders between SOI and EOI slots.

    :param block_count: Number of physical blocks in the arena.
    :param soi_slot: Slot that must begin every proposed order.
    :param eoi_slot: Slot that must end every proposed order.
    :param max_blocks: Maximum number of slots in a proposed order.
    :return: Slot orders from shortest to longest.
    :raises ValueError: If the counts or endpoint slots are invalid.
    """
    if block_count <= 0:
        raise ValueError("Block count must be positive")
    if max_blocks <= 0:
        raise ValueError("Maximum block count must be positive")
    if not 0 <= soi_slot < block_count:
        raise ValueError("SOI slot is out of bounds")
    if not 0 <= eoi_slot < block_count:
        raise ValueError("EOI slot is out of bounds")

    bounded_max_blocks = min(max_blocks, block_count)

    if soi_slot == eoi_slot:
        yield (soi_slot,)
        return

    if bounded_max_blocks < 2:
        return

    middle_slots = tuple(
        slot
        for slot in range(block_count)
        if slot not in (soi_slot, eoi_slot)
    )

    for order_length in range(2, bounded_max_blocks + 1):
        middle_count = order_length - 2
        for middle_order in permutations(middle_slots, middle_count):
            yield (soi_slot, *middle_order, eoi_slot)


def find_parseable_jpeg_candidates(
    arena_blocks: list[bytes],
    max_blocks: int,
) -> tuple[JpegRecoveryCandidate, ...]:
    """
    Find JPEG candidates without using a manifest or known slot order.

    :param arena_blocks: Equal-sized blocks in physical arena order.
    :param max_blocks: Maximum number of blocks in an attempted JPEG.
    :return: Structurally valid JPEG candidates in search order.
    :raises ValueError: If the arena or maximum block count is invalid.
    """
    if max_blocks <= 0:
        raise ValueError("Maximum block count must be positive")

    soi_candidates = find_marker_candidates(arena_blocks, SOI)
    eoi_candidates = find_marker_candidates(arena_blocks, EOI)
    results: list[JpegRecoveryCandidate] = []

    for soi_candidate in soi_candidates:
        for eoi_candidate in eoi_candidates:
            slot_orders = iter_candidate_slot_orders(
                block_count=len(arena_blocks),
                soi_slot=soi_candidate.slot_index,
                eoi_slot=eoi_candidate.slot_index,
                max_blocks=max_blocks,
            )

            for slot_order in slot_orders:
                try:
                    jpeg_bytes = assemble_candidate_bytes(
                        arena_blocks=arena_blocks,
                        slot_order=slot_order,
                        soi_candidate=soi_candidate,
                        eoi_candidate=eoi_candidate,
                    )
                    jpeg_info = parse_baseline_jpeg(jpeg_bytes, 0)
                except (ValueError, EOFError):
                    continue

                if jpeg_info.jpeg_end_exclusive != len(jpeg_bytes):
                    continue

                results.append(
                    JpegRecoveryCandidate(
                        slot_order=slot_order,
                        soi_candidate=soi_candidate,
                        eoi_candidate=eoi_candidate,
                        jpeg_bytes=jpeg_bytes,
                        jpeg_info=jpeg_info,
                    )
                )

    return tuple(results)
