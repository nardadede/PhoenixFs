import base64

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
from src.phoenixFs.jpeg.markers import EOI, SOI, find_eoi, find_soi
from src.phoenixFs.jpeg.parser import parse_baseline_jpeg
from src.phoenixFs.recovery.candidates import (
    MarkerCandidate,
    find_marker_candidates,
)
from src.phoenixFs.recovery.search import find_parseable_jpeg_candidates


REAL_BASELINE_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsN"
    "DhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQU"
    "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAIAAgDASIAAhEBAxEB/8QA"
    "HwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIh"
    "MUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW"
    "V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXG"
    "x8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQF"
    "BgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAV"
    "YnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOE"
    "hYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq"
    "8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDg/gz+yl/qP9D9P4aKKK9/A1JexR6PAvGOcf2NT/e/1b1P/9k="
)


def test_blockarena_oracle_reassembles_source_exactly(tmp_path):
    source_data = REAL_BASELINE_JPEG
    block_size = 128

    blocks = split_into_blocks(source_data, block_size)
    extents = group_into_extents(blocks, [2, 2, 2])

    arena = create_empty_arena(block_count=10, block_size=block_size)
    start_slots = [1, 5, 8]
    correct_order = [1, 2, 5, 6, 8, 9]

    for extent, start_slot in zip(extents, start_slots):
        place_extent(arena, extent, start_slot)

    fill_free_slots(
        arena_block=arena,
        occupied_slots=correct_order,
        distractor_blocks=[
            b"ZIP!" * 32,
            b"PNG!" * 32,
            b"RNDM" * 32,
            b"NOPE" * 32,
        ],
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
    soi_candidates = find_marker_candidates(loaded_arena, SOI)
    eoi_candidates = find_marker_candidates(loaded_arena, EOI)

    assert soi_candidates == (
        MarkerCandidate(slot_index=1, byte_offset=0),
    )
    assert eoi_candidates == (
        MarkerCandidate(slot_index=9, byte_offset=17),
    )

    recovery_candidates = find_parseable_jpeg_candidates(
        arena_blocks=loaded_arena,
        max_blocks=6,
    )

    assert len(recovery_candidates) == 1
    recovered_candidate = recovery_candidates[0]
    assert recovered_candidate.slot_order == (1, 2, 5, 6, 8, 9)
    assert recovered_candidate.jpeg_bytes == source_data
    assert recovered_candidate.jpeg_info.jpeg_end_exclusive == len(source_data)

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
    source_jpeg_info = parse_baseline_jpeg(source_data, 0)
    recovered_jpeg_info = parse_baseline_jpeg(recovered_data, 0)

    assert physical_order_data != source_data
    assert recovered_data == source_data
    assert recovered_jpeg_info == source_jpeg_info
    assert (recovered_jpeg_info.width, recovered_jpeg_info.height) == (8, 8)
    assert recovered_jpeg_info.jpeg_end_exclusive == len(recovered_data)
    assert find_soi(recovered_data) == 0
    assert find_eoi(recovered_data) == len(recovered_data) - 2
    assert sha256_file(source_path) == sha256_file(recovered_path)
