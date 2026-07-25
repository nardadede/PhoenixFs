def save_arena(
    path: str,
    arena_block: list[bytes],
) -> None:
    """
    Save fixed-size arena blocks as a raw binary file.

    :param path: Destination path for the arena binary file.
    :param arena_block: Fixed-size blocks forming the arena.
    :return: None.
    :raises ValueError: If the arena is empty, block size is not positive,
        or arena blocks have different sizes.
    :raises OSError: If the arena file cannot be written.
    """
    if not arena_block:
        raise ValueError("Arena must have a value")
    block_size = len(arena_block[0])
    if block_size <= 0:
        raise ValueError("Block size must be a positive value")
    for block in arena_block:
        if len(block) != block_size:
            raise ValueError("All arena blocks must have the same size")

    with open(path, "wb") as arena_file:
        for block in arena_block:
            arena_file.write(block)


def load_arena(
    path: str,
    block_size: int = 4096,
) -> list[bytes]:
    """
    Load fixed-size arena blocks from a raw binary file.

    :param path: Path of the arena binary file.
    :param block_size: Size of each arena block in bytes.
    :return: Arena blocks in physical slot order.
    :raises ValueError: If block_size is not positive, the arena file is
        empty, or its size is not an exact multiple of block_size.
    :raises OSError: If the arena file cannot be read.
    """
    if block_size <= 0:
        raise ValueError("Block size must be a positive value.")
    arena: list[bytes] = []
    with open(path,"rb") as arena_data:
        for data in iter(lambda: arena_data.read(block_size), b""):
            if len(data) < block_size:
                raise ValueError("Read block size must equal block_size.")
            arena.append(data)
    if not arena:
        raise ValueError("Arena list must have a value")
    return arena
    