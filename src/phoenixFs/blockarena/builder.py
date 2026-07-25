def create_empty_arena(block_count: int, block_size: int = 4096) -> list[bytes]:
    """
    Create an arena containing fixed-size zero-filled blocks.

    :param block_count: Number of block slots in the arena.
    :param block_size: Size of each block in bytes.
    :return: A list containing the zero-filled arena blocks.
    :raises ValueError: If block_count or block_size is not positive.
    """
    if block_count <= 0:
        raise ValueError("Block count must be a positive value")
    if block_size <= 0:
        raise ValueError("Block size must be a positive value")
    zero_block = bytes(block_size)
    empty_arena: list[bytes] = []
    for _ in range(block_count):
        empty_arena.append(zero_block)
    return empty_arena


def pad_block(block: bytes, block_size: int = 4096) -> bytes:
    """
    Pad a block with zero bytes to a fixed size. Completing last block missing bytes with zero

    :param block: Block data to pad.
    :param block_size: Required final block size in bytes.
    :return: The block padded to exactly block_size bytes.
    :raises ValueError: If block_size is not positive or the block is
        larger than block_size.
    """
    if block_size <= 0:
        raise ValueError("Block size must be a positive value.")
    if len(block) > block_size:
        raise ValueError("Block length must not exceed block size")
    missing = block_size - len(block)
    missing_bytes = bytes(missing)
    return block + missing_bytes


def place_extent(
        arena_block: list[bytes], 
        extent_block: list[bytes], 
        start_slot: int
) -> None:
    """
    Place an extent into consecutive arena slots in place.

    :param arena_block: Fixed-size block slots forming the arena.
    :param extent_block: Ordered blocks belonging to one extent.
    :param start_slot: Arena slot where the extent will begin.
    :return: None.
    :raises ValueError: If an input is invalid, the extent does not fit,
        or block sizes are inconsistent.
    """
    if not arena_block:
        raise ValueError("Arena must have a value")
    if not extent_block:
        raise ValueError("Extent must have a value")
    if start_slot < 0:
        raise ValueError("Start slot must be a non-negative value")
    if start_slot + len(extent_block) > len(arena_block):
        raise ValueError("Extent does not fit in the arena at the specified start slot")
    block_size = len(arena_block[0])
    if block_size <= 0:
        raise ValueError("Arena block size must be positive")
    for arena_slot in arena_block[1:]:
        if len(arena_slot) != block_size:
            raise ValueError("All arena blocks must have the same size")
    for block in extent_block[:-1]:
        if len(block) != block_size:
            raise ValueError(
                "Non-final extent blocks must match the arena block size"
            )
    last_extent_block = extent_block[-1]
    completed_extent = pad_block(last_extent_block, block_size)
    for value in range(len(extent_block) - 1):
        arena_block[start_slot + value] = extent_block[value]
    arena_block[start_slot + len(extent_block) - 1] = completed_extent

