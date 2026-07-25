
def reassemble_from_slots(arena_block: list[bytes], slot_orders: list[int], source_size: int) -> bytes:
    """
    Reassemble original data from arena slots using the known correct order.

    :param arena_block: Fixed-size block slots forming the arena.
    :param slot_orders: Arena slot numbers in original logical block order.
    :param source_size: Original data size before block padding.
    :return: Reassembled data trimmed to the original size.
    :raises ValueError: If an input is invalid, arena block sizes differ,
        a slot is repeated or outside the arena, or the number of slots
        does not match the source size.
    """
    if not arena_block:
        raise ValueError("Arena block is empty.")
    if not slot_orders:
        raise ValueError("Slot orders list is empty.")
    if source_size <= 0:
        raise ValueError("Source size must be positive.")
    block_size = len(arena_block[0])
    if block_size <= 0:
        raise ValueError("Arena block size must be positive.")
    for arena_slot in arena_block[1:]:
        if len(arena_slot) != block_size:
            raise ValueError(
                "All arena blocks must have the same size."
            )
    required_slot_count = (
        source_size + block_size - 1
    ) // block_size
    if len(slot_orders) != required_slot_count:
        raise ValueError(
            "Slot order length does not match the source size."
        )
    if len(set(slot_orders)) != len(slot_orders):
        raise ValueError(
            "Slot order must not contain repeated slots."
        )
    result: list[bytes] = []
    for slot_order in slot_orders:
        if slot_order < 0 or slot_order >= len(arena_block):
            raise ValueError(f"Slot order {slot_order} is out of bounds.")
        result.append(arena_block[slot_order])
    return b"".join(result)[:source_size]