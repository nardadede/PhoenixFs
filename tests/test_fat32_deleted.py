import pytest

from src.phoenixFs.fat32.deleted import (
    find_deleted_jpeg_entries,
    is_deleted_jpeg_entry,
)
from src.phoenixFs.fat32.directory import (
    FAT32_DELETED_ENTRY_MARKER,
    FAT32_DIRECTORY_ATTRIBUTE,
    FAT32_VOLUME_ID_ATTRIBUTE,
    Fat32DirectoryEntry,
)


def _deleted_short_name(extension: bytes = b"JPG") -> bytes:
    if len(extension) != 3:
        raise ValueError("Test extension must contain exactly 3 bytes.")
    return bytes([FAT32_DELETED_ENTRY_MARKER]) + b"HOTO   " + extension


def _build_parsed_entry(
    *,
    raw_short_name: bytes | None = None,
    attributes: int = 0x20,
    first_cluster: int = 2,
    file_size: int = 100,
    deleted: bool = True,
) -> Fat32DirectoryEntry:
    return Fat32DirectoryEntry(
        raw_short_name=(
            _deleted_short_name()
            if raw_short_name is None
            else raw_short_name
        ),
        attributes=attributes,
        first_cluster=first_cluster,
        file_size=file_size,
        deleted=deleted,
    )


@pytest.mark.parametrize("extension", [b"JPG", b"jpg"])
def test_is_deleted_jpeg_entry_accepts_jpg_extension_case_insensitively(
    extension,
):
    entry = _build_parsed_entry(
        raw_short_name=_deleted_short_name(extension),
    )

    assert is_deleted_jpeg_entry(entry) is True


@pytest.mark.parametrize(
    "entry",
    [
        _build_parsed_entry(deleted=False),
        _build_parsed_entry(attributes=FAT32_DIRECTORY_ATTRIBUTE),
        _build_parsed_entry(attributes=FAT32_VOLUME_ID_ATTRIBUTE),
        _build_parsed_entry(file_size=0),
        _build_parsed_entry(first_cluster=0),
        _build_parsed_entry(first_cluster=1),
        _build_parsed_entry(raw_short_name=_deleted_short_name(b"PNG")),
    ],
    ids=[
        "not-deleted",
        "directory",
        "volume-label",
        "empty-file",
        "cluster-zero",
        "cluster-one",
        "other-extension",
    ],
)
def test_is_deleted_jpeg_entry_rejects_non_candidates(entry):
    assert is_deleted_jpeg_entry(entry) is False


def _build_short_directory_entry(
    *,
    raw_short_name: bytes = _deleted_short_name(),
    attributes: int = 0x20,
    first_cluster: int = 2,
    file_size: int = 100,
) -> bytes:
    if len(raw_short_name) != 11:
        raise ValueError("Test short name must contain exactly 11 bytes.")

    entry = bytearray(32)
    entry[0:11] = raw_short_name
    entry[11] = attributes
    entry[20:22] = (first_cluster >> 16).to_bytes(
        2,
        byteorder="little",
    )
    entry[26:28] = (first_cluster & 0xFFFF).to_bytes(
        2,
        byteorder="little",
    )
    entry[28:32] = file_size.to_bytes(4, byteorder="little")
    return bytes(entry)


def test_find_deleted_jpeg_entries_filters_entries_and_preserves_order():
    first_name = bytes([FAT32_DELETED_ENTRY_MARKER]) + b"IRST   JPG"
    second_name = bytes([FAT32_DELETED_ENTRY_MARKER]) + b"ECOND  jpg"
    directory_data = b"".join(
        (
            _build_short_directory_entry(
                raw_short_name=first_name,
                first_cluster=4,
            ),
            _build_short_directory_entry(
                raw_short_name=b"ACTIVE  JPG",
                first_cluster=5,
            ),
            _build_short_directory_entry(
                attributes=FAT32_DIRECTORY_ATTRIBUTE,
                first_cluster=6,
            ),
            _build_short_directory_entry(
                attributes=FAT32_VOLUME_ID_ATTRIBUTE,
                first_cluster=7,
            ),
            _build_short_directory_entry(
                file_size=0,
                first_cluster=0,
            ),
            _build_short_directory_entry(
                raw_short_name=_deleted_short_name(b"TXT"),
                first_cluster=8,
            ),
            _build_short_directory_entry(
                raw_short_name=second_name,
                first_cluster=9,
            ),
        )
    )

    results = find_deleted_jpeg_entries(directory_data)

    assert isinstance(results, tuple)
    assert tuple(entry.raw_short_name for entry in results) == (
        first_name,
        second_name,
    )


def test_find_deleted_jpeg_entries_returns_empty_tuple_for_empty_data():
    assert find_deleted_jpeg_entries(b"") == ()


def test_find_deleted_jpeg_entries_returns_empty_tuple_when_none_match():
    active_jpeg = _build_short_directory_entry(
        raw_short_name=b"ACTIVE  JPG",
    )
    deleted_text = _build_short_directory_entry(
        raw_short_name=_deleted_short_name(b"TXT"),
    )

    assert find_deleted_jpeg_entries(active_jpeg + deleted_text) == ()


def test_find_deleted_jpeg_entries_stops_at_end_of_directory_marker():
    candidate = _build_short_directory_entry(first_cluster=3)
    end_marker = bytes(32)
    invalid_trailing_entry = _build_short_directory_entry(first_cluster=1)

    results = find_deleted_jpeg_entries(
        candidate + end_marker + invalid_trailing_entry
    )

    assert len(results) == 1
    assert results[0].first_cluster == 3


def test_find_deleted_jpeg_entries_skips_long_file_name_records():
    deleted_lfn_record = _build_short_directory_entry(
        attributes=0x0F,
        first_cluster=1,
    )
    candidate = _build_short_directory_entry(first_cluster=4)

    results = find_deleted_jpeg_entries(deleted_lfn_record + candidate)

    assert len(results) == 1
    assert results[0].first_cluster == 4


@pytest.mark.parametrize("directory_data", [b"A", b"A" * 31, b"A" * 33])
def test_find_deleted_jpeg_entries_propagates_incomplete_entry_error(
    directory_data,
):
    with pytest.raises(EOFError, match="incomplete entry"):
        find_deleted_jpeg_entries(directory_data)


def test_find_deleted_jpeg_entries_propagates_invalid_entry_error():
    invalid_entry = _build_short_directory_entry(first_cluster=1)

    with pytest.raises(ValueError, match="invalid first cluster"):
        find_deleted_jpeg_entries(invalid_entry)
