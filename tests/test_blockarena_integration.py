from src.phoenixFs.blockarena.builder import (
    create_empty_arena,
    fill_free_slots,
    place_extent,
)
from src.phoenixFs.blockarena.fragmenter import (
    group_into_extents,
    split_into_blocks,
)
from src.phoenixFs.blockarena.manifest import (
    create_manifest,
    load_manifest,
    save_manifest,
)
from src.phoenixFs.blockarena.oracle import reassemble_from_slots
from src.phoenixFs.blockarena.storage import load_arena, save_arena
from src.phoenixFs.core.hashing import sha256_file
from src.phoenixFs.jpeg.markers import find_eoi, find_soi


def test_blockarena_oracle_reassembles_source_exactly(tmp_path):
    source_data = b"\xff\xd8ABCDEFGHIJKLMN\xff\xd9"
    block_size = 4

    blocks = split_into_blocks(source_data, block_size)
    extents = group_into_extents(blocks, [2, 2, 1])

    arena = create_empty_arena(block_count=9, block_size=block_size)
    start_slots = [1, 5, 3]
    correct_order = [1, 2, 5, 6, 3]

    for extent, start_slot in zip(extents, start_slots):
        place_extent(arena, extent, start_slot)

    fill_free_slots(
        arena_block=arena,
        occupied_slots=correct_order,
        distractor_blocks=[b"ZIP!", b"PNG!", b"RNDM", b"NOPE"],
    )

    manifest = create_manifest(
        source_size=len(source_data),
        slot_orders=correct_order,
    )

    arena_path = tmp_path / "arena.bin"
    manifest_path = tmp_path / "manifest.json"
    source_path = tmp_path / "source.jpg"
    recovered_path = tmp_path / "recovered.jpg"

    save_arena(str(arena_path), arena)
    save_manifest(str(manifest_path), manifest)
    source_path.write_bytes(source_data)

    loaded_arena = load_arena(str(arena_path), block_size)
    loaded_manifest = load_manifest(str(manifest_path))
    loaded_source_size = loaded_manifest["source_size"]
    loaded_correct_order = loaded_manifest["correct_order"]

    assert isinstance(loaded_source_size, int)
    assert isinstance(loaded_correct_order, list)

    recovered_data = reassemble_from_slots(
        arena_block=loaded_arena,
        slot_orders=loaded_correct_order,
        source_size=loaded_source_size,
    )
    recovered_path.write_bytes(recovered_data)

    physical_order_data = b"".join(loaded_arena)[:len(source_data)]

    assert physical_order_data != source_data
    assert recovered_data == source_data
    assert find_soi(recovered_data) == 0
    assert find_eoi(recovered_data) == len(recovered_data) - 2
    assert sha256_file(source_path) == sha256_file(recovered_path)
