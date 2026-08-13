from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class MarkerCandidate:
    """
    Represent a JPEG marker candidate found inside a physical arena slot.

    :param slot_index: Physical arena slot containing the marker.
    :param byte_offset: Byte index where the marker begins inside the slot.
    """
    slot_index: int
    byte_offset: int

def find_marker_candidates(
    arena_blocks: list[bytes],
    marker: bytes,
) -> tuple[MarkerCandidate, ...]:
    """
    Find all in-block occurrences of a two-byte JPEG marker in an arena.

    :param arena_blocks: Equal-sized blocks in physical arena order.
    :param marker: Two-byte JPEG marker beginning with FF.
    :return: Marker candidates in physical slot and byte-offset order.
    :raises ValueError: If the arena or marker is invalid.
    """
    if not arena_blocks:
        raise ValueError("Arena must contain at least one block.")
    if len(marker) != 2:
        raise ValueError("Marker must contain exactly two bytes.")
    if marker[0] != 0xFF:
        raise ValueError("Marker must start with 0xFF")
    block_size = len(arena_blocks[0])
    if block_size == 0:
        raise ValueError("Arena block size must be positive.")
    for arena_block in arena_blocks:
        if block_size != len(arena_block):
            raise ValueError("All arena blocks must have the same size.")
    candidates: list[MarkerCandidate] = []
    for slot_index, block in enumerate(arena_blocks):
        search_offset = 0
        while True:
            byte_offset = block.find(marker, search_offset)
            if byte_offset == -1:
                break
            candidate = MarkerCandidate(
                slot_index=slot_index,
                byte_offset=byte_offset,
            )
            candidates.append(candidate)
            search_offset = byte_offset + 1
    return tuple(candidates)