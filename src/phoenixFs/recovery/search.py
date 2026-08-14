from collections.abc import Iterator
from dataclasses import dataclass

from ..jpeg.markers import EOI, SOI
from ..jpeg.parser import BaselineJpegInfo, parse_baseline_jpeg
from .assembler import assemble_candidate_bytes, assemble_candidate_prefix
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


def iter_viable_slot_orders(
    arena_blocks: list[bytes],
    soi_candidate: MarkerCandidate,
    eoi_candidate: MarkerCandidate,
    max_blocks: int,
) -> Iterator[tuple[int, ...]]:
    """
    Yield slot orders while pruning structurally invalid JPEG prefixes.

    :param arena_blocks: Equal-sized blocks in physical arena order.
    :param soi_candidate: Location of the candidate SOI marker.
    :param eoi_candidate: Location of the candidate EOI marker.
    :param max_blocks: Maximum number of slots in a proposed order.
    :return: Viable slot orders ending with the EOI slot.
    :raises ValueError: If the arena, candidates, or maximum block count is invalid.
    """
    if max_blocks <= 0:
        raise ValueError("Maximum block count must be positive.")
    if not arena_blocks:
        raise ValueError("Arena must contain at least one block.")
    if not 0 <= soi_candidate.slot_index < len(arena_blocks):
        raise ValueError("SOI slot is out of bounds.")
    if not 0 <= eoi_candidate.slot_index < len(arena_blocks):
        raise ValueError("EOI slot is out of bounds.")

    bounded_max_blocks = min(max_blocks, len(arena_blocks))
    soi_slot = soi_candidate.slot_index
    eoi_slot = eoi_candidate.slot_index
    start_order = (soi_slot,)

    if soi_slot == eoi_slot:
        prefix_bytes = assemble_candidate_prefix(
            arena_blocks=arena_blocks,
            slot_order=start_order,
            soi_candidate=soi_candidate,
        )
        if is_viable_jpeg_prefix(prefix_bytes):
            yield start_order
        return

    if bounded_max_blocks < 2:
        return

    middle_slots = tuple(
        slot
        for slot in range(len(arena_blocks))
        if slot not in (soi_slot, eoi_slot)
    )
    stack = [start_order]

    while stack:
        partial_order = stack.pop()
        prefix_bytes = assemble_candidate_prefix(
            arena_blocks=arena_blocks,
            slot_order=partial_order,
            soi_candidate=soi_candidate,
        )

        if not is_viable_jpeg_prefix(prefix_bytes):
            continue

        if len(partial_order) + 1 <= bounded_max_blocks:
            yield partial_order + (eoi_slot,)

        if len(partial_order) + 2 > bounded_max_blocks:
            continue

        for middle_slot in reversed(middle_slots):
            if middle_slot not in partial_order:
                stack.append(partial_order + (middle_slot,))


def iter_parseable_jpeg_candidates(
    arena_blocks: list[bytes],
    max_blocks: int,
) -> Iterator[JpegRecoveryCandidate]:
    """
    Yield parseable JPEG candidates using viable-prefix pruning.

    :param arena_blocks: Equal-sized blocks in physical arena order.
    :param max_blocks: Maximum number of blocks in an attempted JPEG.
    :return: Structurally valid JPEG recovery candidates.
    :raises ValueError: If the arena or maximum block count is invalid.
    """
    if max_blocks <= 0:
        raise ValueError("Maximum block count must be positive.")

    soi_candidates = find_marker_candidates(arena_blocks, SOI)
    eoi_candidates = find_marker_candidates(arena_blocks, EOI)

    for soi_candidate in soi_candidates:
        for eoi_candidate in eoi_candidates:
            for slot_order in iter_viable_slot_orders(
                arena_blocks=arena_blocks,
                soi_candidate=soi_candidate,
                eoi_candidate=eoi_candidate,
                max_blocks=max_blocks,
            ):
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

                recovery_candidate = JpegRecoveryCandidate(
                    slot_order=slot_order,
                    soi_candidate=soi_candidate,
                    eoi_candidate=eoi_candidate,
                    jpeg_bytes=jpeg_bytes,
                    jpeg_info=jpeg_info,
                )
                yield recovery_candidate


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
    return tuple(
        iter_parseable_jpeg_candidates(
            arena_blocks=arena_blocks,
            max_blocks=max_blocks,
        )
    )
