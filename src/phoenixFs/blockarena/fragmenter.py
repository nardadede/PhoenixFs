def split_into_blocks(data: bytes, block_size: int = 4096) -> list[bytes]:
    """
    Split a bytes object into blocks of a specified size.
    """
    if block_size <= 0:
        raise ValueError("Block size must be a positive integer")
    blocks: list[bytes] = []
    for start in range(0, len(data), block_size):
        blocks.append(data[start:start + block_size])

    return blocks


def group_into_extents(blocks: list[bytes], extent_sizes: list[int]) -> list[list[bytes]]:
    """
    Group ordered blocks into extents with the requested sizes.

    :param blocks: Blocks in their original logical order.
    :param extent_sizes: Number of blocks to place in each extent.
    :return: A list of extents containing the original blocks in order.
    :raises ValueError: If an extent size is not positive or the sizes
        do not cover all blocks exactly.
    """
    start = 0
    extent_blocks: list[list[bytes]] = []
    if len(blocks) != sum(extent_sizes):
        raise ValueError("Total extent sizes must equal the number of blocks")

    for extent_size in extent_sizes:
        if extent_size <= 0:
            raise ValueError("Extent sizes must be a positive integer")
        extent_blocks.append(blocks[start:start + extent_size])
        start += extent_size
    return extent_blocks
         