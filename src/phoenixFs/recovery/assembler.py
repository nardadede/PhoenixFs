from ..jpeg.markers import EOI, SOI
from .candidates import MarkerCandidate

def assemble_candidate_bytes(
    arena_blocks: list[bytes],
    slot_order: tuple[int, ...],
    soi_candidate: MarkerCandidate,
    eoi_candidate: MarkerCandidate,
) -> bytes:
    """
    Assemble bytes for a proposed slot order bounded by SOI and EOI.

    :param arena_blocks: Equal-sized blocks in physical arena order.
    :param slot_order: Physical slot indexes in proposed logical file order.
    :param soi_candidate: Location of the SOI marker in the first slot.
    :param eoi_candidate: Location of the EOI marker in the last slot.
    :return: Candidate bytes beginning with SOI and ending with EOI.
    :raises ValueError: If the arena, slot order, or marker candidates are invalid.
    """
    if not arena_blocks:
        raise ValueError("Arena must contain at least one block.")
    block_size = len(arena_blocks[0])
    if block_size == 0:
        raise ValueError("Arena block size must be positive.")
    for arena_block in arena_blocks:
        if len(arena_block) != block_size:
            raise ValueError("All arena blocks must have the same size.")
    if not slot_order:
        raise ValueError("Slot order must contain at least one slot.")
    if len(set(slot_order)) != len(slot_order):
        raise ValueError("Slot order must not contain repeated slots.")
    for slot in slot_order:
        if 0 <= slot < len(arena_blocks):
            continue
        raise ValueError("Slot order contains an out-of-bounds slot")
    if slot_order[0] != soi_candidate.slot_index:
        raise ValueError("SOI candidate must belong to the first ordered slot")
    if slot_order[-1] != eoi_candidate.slot_index:
        raise ValueError("EOI candidate must belong to the last ordered slot")
    if eoi_candidate.byte_offset < 0 or eoi_candidate.byte_offset + 2 > block_size:
        raise ValueError("EOI candidate offset is out of bounds.")
    if soi_candidate.byte_offset < 0 or soi_candidate.byte_offset + 2 > block_size:
        raise ValueError("SOI candidate offset is out of bounds.")
    soi_block = arena_blocks[soi_candidate.slot_index]
    if soi_block[soi_candidate.byte_offset: soi_candidate.byte_offset + 2] != SOI:
        raise ValueError("SOI candidate does not point to an SOI marker.")
    eoi_block = arena_blocks[eoi_candidate.slot_index]
    if eoi_block[eoi_candidate.byte_offset: eoi_candidate.byte_offset + 2] != EOI:
        raise ValueError("EOI candidate does not point to an EOI marker.")
    if len(slot_order) == 1:
        if soi_candidate.byte_offset >= eoi_candidate.byte_offset:
            raise ValueError("SOI candidate must come before EOI candidate")
        return arena_blocks[slot_order[0]][soi_candidate.byte_offset : eoi_candidate.byte_offset + 2]
    else:
        parts: list[bytes] = []
        parts.append(arena_blocks[slot_order[0]][soi_candidate.byte_offset:])
        for middle_slot in slot_order[1:-1]:
            parts.append(arena_blocks[middle_slot])
        parts.append(arena_blocks[slot_order[-1]][:eoi_candidate.byte_offset + 2])
        return b"".join(parts)


def assemble_candidate_prefix(
    arena_blocks: list[bytes],
    slot_order: tuple[int, ...],
    soi_candidate: MarkerCandidate,
) -> bytes:
    """
    Assemble a partial JPEG candidate beginning at its SOI marker.

    :param arena_blocks: Equal-sized blocks in physical arena order.
    :param slot_order: Selected slot indexes in proposed logical order.
    :param soi_candidate: Location of the SOI marker in the first slot.
    :return: Combined bytes beginning at the SOI marker.
    :raises ValueError: If the arena, slot order, or SOI candidate is invalid.
    """
    if not arena_blocks:
        raise ValueError("Arena must contain at least one block.")
    block_size = len(arena_blocks[0])
    if block_size <= 0:
        raise ValueError("Arena block size must be positive.")
    for block in arena_blocks:
        if len(block) != block_size:
            raise ValueError("All arena blocks must have the same size.")
    if not slot_order:
        raise ValueError("Slot order must contain at least one slot.")
    if len(set(slot_order)) != len(slot_order):
        raise ValueError("Slot order must not contain repeated slots.")
    for slot in slot_order:
        if not 0 <= slot < len(arena_blocks):
            raise ValueError("Slot order contains an out-of-bounds slot.")
    if slot_order[0] != soi_candidate.slot_index:
        raise ValueError("SOI candidate must belong to the first ordered slot.")
    if soi_candidate.byte_offset < 0 or soi_candidate.byte_offset + 2 > block_size:
        raise ValueError("SOI candidate offset is out of bounds.")
    soi_block = arena_blocks[soi_candidate.slot_index]
    if soi_block[soi_candidate.byte_offset : soi_candidate.byte_offset + 2] != SOI:
        raise ValueError("SOI candidate does not point to an SOI marker.")
    parts: list[bytes] = []
    parts.append(soi_block[soi_candidate.byte_offset:])
    for remaining_slot in slot_order[1:]:
        parts.append(arena_blocks[remaining_slot])
    return b"".join(parts)