import pytest

from src.phoenixFs.blockarena.storage import load_arena, save_arena


def test_save_arena_writes_blocks_in_physical_order(tmp_path):
    arena_path = tmp_path / "arena.bin"
    arena = [b"ABCD", b"EFGH", b"IJ\x00\x00"]

    result = save_arena(str(arena_path), arena)

    assert result is None
    assert arena_path.read_bytes() == b"ABCDEFGHIJ\x00\x00"


def test_save_arena_does_not_modify_arena(tmp_path):
    arena_path = tmp_path / "arena.bin"
    arena = [b"ABCD", b"EFGH"]
    original_arena = arena.copy()

    save_arena(str(arena_path), arena)

    assert arena == original_arena


def test_save_arena_replaces_existing_file(tmp_path):
    arena_path = tmp_path / "arena.bin"
    arena_path.write_bytes(b"old data")

    save_arena(str(arena_path), [b"ABCD", b"EFGH"])

    assert arena_path.read_bytes() == b"ABCDEFGH"


def test_save_arena_rejects_empty_arena(tmp_path):
    with pytest.raises(ValueError):
        save_arena(str(tmp_path / "arena.bin"), [])


def test_save_arena_rejects_zero_sized_blocks(tmp_path):
    with pytest.raises(ValueError):
        save_arena(str(tmp_path / "arena.bin"), [b"", b""])


def test_save_arena_rejects_inconsistent_block_sizes(tmp_path):
    with pytest.raises(ValueError):
        save_arena(
            str(tmp_path / "arena.bin"),
            [b"ABCD", b"EFG"],
        )


def test_save_arena_validates_before_replacing_existing_file(tmp_path):
    arena_path = tmp_path / "arena.bin"
    arena_path.write_bytes(b"old data")

    with pytest.raises(ValueError):
        save_arena(str(arena_path), [b"ABCD", b"EFG"])

    assert arena_path.read_bytes() == b"old data"


def test_save_arena_raises_when_parent_directory_does_not_exist(tmp_path):
    missing_path = tmp_path / "missing" / "arena.bin"

    with pytest.raises(FileNotFoundError):
        save_arena(str(missing_path), [b"ABCD"])


def test_load_arena_reads_blocks_in_physical_order(tmp_path):
    arena_path = tmp_path / "arena.bin"
    arena_path.write_bytes(b"ABCDEFGHIJ\x00\x00")

    arena = load_arena(str(arena_path), block_size=4)

    assert arena == [b"ABCD", b"EFGH", b"IJ\x00\x00"]


def test_load_arena_uses_default_block_size(tmp_path):
    arena_path = tmp_path / "arena.bin"
    blocks = [bytes(4096), b"A" * 4096]
    arena_path.write_bytes(b"".join(blocks))

    assert load_arena(str(arena_path)) == blocks


def test_save_and_load_arena_round_trip(tmp_path):
    arena_path = tmp_path / "arena.bin"
    original_arena = [b"ABCD", b"EFGH", b"IJ\x00\x00"]

    save_arena(str(arena_path), original_arena)
    loaded_arena = load_arena(str(arena_path), block_size=4)

    assert loaded_arena == original_arena


@pytest.mark.parametrize("block_size", [0, -1, -4096])
def test_load_arena_rejects_non_positive_block_size(tmp_path, block_size):
    arena_path = tmp_path / "arena.bin"
    arena_path.write_bytes(b"ABCD")

    with pytest.raises(ValueError):
        load_arena(str(arena_path), block_size=block_size)


def test_load_arena_rejects_empty_file(tmp_path):
    arena_path = tmp_path / "arena.bin"
    arena_path.write_bytes(b"")

    with pytest.raises(ValueError):
        load_arena(str(arena_path), block_size=4)


def test_load_arena_rejects_partial_final_block(tmp_path):
    arena_path = tmp_path / "arena.bin"
    arena_path.write_bytes(b"ABCDE")

    with pytest.raises(ValueError):
        load_arena(str(arena_path), block_size=4)


def test_load_arena_raises_when_file_does_not_exist(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_arena(str(tmp_path / "missing.bin"), block_size=4)
