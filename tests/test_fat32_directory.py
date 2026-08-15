import pytest

from src.phoenixFs.fat32.directory import (
    FAT32_DELETED_ENTRY_MARKER,
    FAT32_MAX_DIRECTORY_SIZE,
    Fat32DirectoryEntry,
    Fat32DirectoryEntryKind,
    classify_fat32_directory_entry,
    iter_fat32_short_directory_entries,
    parse_fat32_short_directory_entry,
    read_fat32_directory_data,
)
from src.phoenixFs.fat32.layout import Fat32Layout


def _build_parsed_directory_entry(
    *,
    attributes: int,
    deleted: bool = False,
) -> Fat32DirectoryEntry:
    return Fat32DirectoryEntry(
        raw_short_name=b"PHOTO   JPG",
        attributes=attributes,
        first_cluster=2,
        file_size=100,
        deleted=deleted,
    )


@pytest.mark.parametrize("attributes", [0x00, 0x01, 0x20, 0x21])
def test_classify_fat32_directory_entry_identifies_regular_file(attributes):
    entry = _build_parsed_directory_entry(attributes=attributes)

    assert (
        classify_fat32_directory_entry(entry)
        is Fat32DirectoryEntryKind.REGULAR_FILE
    )


@pytest.mark.parametrize("attributes", [0x10, 0x30])
def test_classify_fat32_directory_entry_identifies_directory(attributes):
    entry = _build_parsed_directory_entry(attributes=attributes)

    assert (
        classify_fat32_directory_entry(entry)
        is Fat32DirectoryEntryKind.DIRECTORY
    )


def test_classify_fat32_directory_entry_identifies_volume_label():
    entry = _build_parsed_directory_entry(attributes=0x08)

    assert (
        classify_fat32_directory_entry(entry)
        is Fat32DirectoryEntryKind.VOLUME_LABEL
    )


def test_classify_fat32_directory_entry_preserves_deleted_entry_type():
    entry = _build_parsed_directory_entry(
        attributes=0x20,
        deleted=True,
    )

    assert (
        classify_fat32_directory_entry(entry)
        is Fat32DirectoryEntryKind.REGULAR_FILE
    )


@pytest.mark.parametrize("attributes", [0x0F, 0x4F, 0x8F, 0xCF])
def test_classify_fat32_directory_entry_rejects_long_name_attributes(
    attributes,
):
    entry = _build_parsed_directory_entry(attributes=attributes)

    with pytest.raises(ValueError, match="Long file name attributes"):
        classify_fat32_directory_entry(entry)


@pytest.mark.parametrize("attributes", [0x18, 0x38, 0xD8])
def test_classify_fat32_directory_entry_rejects_conflicting_type_bits(
    attributes,
):
    entry = _build_parsed_directory_entry(attributes=attributes)

    with pytest.raises(ValueError, match="both a directory and a volume label"):
        classify_fat32_directory_entry(entry)


def _build_short_directory_entry(
    *,
    raw_short_name: bytes = b"PHOTO   JPG",
    attributes: int = 0x20,
    first_cluster: int = 0x0012ABCD,
    file_size: int = 18_000,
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


def test_parse_fat32_short_directory_entry_returns_expected_fields():
    entry_data = _build_short_directory_entry(
        raw_short_name=b"PHOTO   JPG",
        attributes=0x21,
        first_cluster=0x0012ABCD,
        file_size=18_000,
    )

    result = parse_fat32_short_directory_entry(entry_data)

    assert result == Fat32DirectoryEntry(
        raw_short_name=b"PHOTO   JPG",
        attributes=0x21,
        first_cluster=0x0012ABCD,
        file_size=18_000,
        deleted=False,
    )


def test_parse_fat32_short_directory_entry_marks_deleted_entry():
    raw_name = bytes([FAT32_DELETED_ENTRY_MARKER]) + b"HOTO   JPG"
    entry_data = _build_short_directory_entry(raw_short_name=raw_name)

    result = parse_fat32_short_directory_entry(entry_data)

    assert result.raw_short_name == raw_name
    assert result.deleted is True


def test_parse_fat32_short_directory_entry_accepts_zero_first_cluster():
    entry_data = _build_short_directory_entry(
        raw_short_name=b"EMPTY   TXT",
        first_cluster=0,
        file_size=0,
    )

    result = parse_fat32_short_directory_entry(entry_data)

    assert result.first_cluster == 0
    assert result.file_size == 0


def test_parse_fat32_short_directory_entry_accepts_maximum_cluster():
    entry_data = _build_short_directory_entry(
        first_cluster=0x0FFFFFEF,
    )

    assert (
        parse_fat32_short_directory_entry(entry_data).first_cluster
        == 0x0FFFFFEF
    )


def test_parse_fat32_short_directory_entry_ignores_trailing_bytes():
    entry_data = _build_short_directory_entry() + b"NEXT ENTRY"

    result = parse_fat32_short_directory_entry(entry_data)

    assert result.raw_short_name == b"PHOTO   JPG"
    assert result.file_size == 18_000


@pytest.mark.parametrize("entry_size", [0, 1, 31])
def test_parse_fat32_short_directory_entry_rejects_incomplete_record(
    entry_size,
):
    with pytest.raises(EOFError, match="directory entry is incomplete"):
        parse_fat32_short_directory_entry(b"A" * entry_size)


def test_parse_fat32_short_directory_entry_rejects_end_marker():
    entry_data = bytes(32)

    with pytest.raises(ValueError, match="End-of-directory marker"):
        parse_fat32_short_directory_entry(entry_data)


@pytest.mark.parametrize("attributes", [0x0F, 0x4F, 0x8F, 0xCF])
def test_parse_fat32_short_directory_entry_rejects_long_name_record(
    attributes,
):
    entry_data = _build_short_directory_entry(attributes=attributes)

    with pytest.raises(ValueError, match="Long file name record"):
        parse_fat32_short_directory_entry(entry_data)


@pytest.mark.parametrize(
    "first_cluster",
    [1, 0x0FFFFFF0, 0x0FFFFFF7, 0x0FFFFFF8, 0x0FFFFFFF, 0x10000000],
)
def test_parse_fat32_short_directory_entry_rejects_invalid_first_cluster(
    first_cluster,
):
    entry_data = _build_short_directory_entry(
        first_cluster=first_cluster,
    )

    with pytest.raises(ValueError, match="invalid first cluster"):
        parse_fat32_short_directory_entry(entry_data)


def _build_directory_layout(
    *,
    cluster_size_bytes: int = 32,
    data_cluster_count: int = 6,
) -> Fat32Layout:
    return Fat32Layout(
        volume_start_byte_offset=0,
        fat_start_byte_offset=0,
        data_start_byte_offset=64,
        cluster_size_bytes=cluster_size_bytes,
        data_cluster_count=data_cluster_count,
    )


def _build_directory_disk(
    layout: Fat32Layout,
    *,
    fat_entries: dict[int, int],
    cluster_data: dict[int, bytes],
) -> bytes:
    disk_data = bytearray(
        layout.data_start_byte_offset
        + layout.data_cluster_count * layout.cluster_size_bytes
    )

    for cluster_number, entry_value in fat_entries.items():
        entry_offset = layout.fat_start_byte_offset + cluster_number * 4
        disk_data[entry_offset : entry_offset + 4] = entry_value.to_bytes(
            4,
            byteorder="little",
        )

    for cluster_number, content in cluster_data.items():
        if len(content) != layout.cluster_size_bytes:
            raise ValueError("Test cluster data has an unexpected size.")
        cluster_offset = (
            layout.data_start_byte_offset
            + (cluster_number - 2) * layout.cluster_size_bytes
        )
        disk_data[
            cluster_offset : cluster_offset + layout.cluster_size_bytes
        ] = content

    return bytes(disk_data)


def test_read_fat32_directory_data_reads_single_cluster():
    layout = _build_directory_layout()
    directory_bytes = b"D" * layout.cluster_size_bytes
    disk_data = _build_directory_disk(
        layout,
        fat_entries={2: 0x0FFFFFFF},
        cluster_data={2: directory_bytes},
    )

    assert read_fat32_directory_data(disk_data, layout, 2) == directory_bytes


def test_read_fat32_directory_data_follows_fragmented_chain_order():
    layout = _build_directory_layout()
    disk_data = _build_directory_disk(
        layout,
        fat_entries={2: 6, 6: 3, 3: 0x0FFFFFF8},
        cluster_data={
            2: b"A" * layout.cluster_size_bytes,
            6: b"B" * layout.cluster_size_bytes,
            3: b"C" * layout.cluster_size_bytes,
        },
    )

    result = read_fat32_directory_data(disk_data, layout, 2)

    assert result == b"A" * 32 + b"B" * 32 + b"C" * 32


def test_read_fat32_directory_data_rejects_oversized_directory():
    layout = _build_directory_layout(
        cluster_size_bytes=FAT32_MAX_DIRECTORY_SIZE + 32,
        data_cluster_count=1,
    )
    disk_data = bytearray(12)
    disk_data[8:12] = (0x0FFFFFFF).to_bytes(4, byteorder="little")

    with pytest.raises(ValueError, match="maximum supported size"):
        read_fat32_directory_data(bytes(disk_data), layout, 2)


@pytest.mark.parametrize("first_cluster", [0, 1])
def test_read_fat32_directory_data_rejects_invalid_first_cluster(
    first_cluster,
):
    with pytest.raises(ValueError, match="must be at least 2"):
        read_fat32_directory_data(
            b"\x00" * 96,
            _build_directory_layout(data_cluster_count=1),
            first_cluster,
        )


def test_read_fat32_directory_data_rejects_truncated_cluster():
    layout = _build_directory_layout(data_cluster_count=1)
    disk_data = _build_directory_disk(
        layout,
        fat_entries={2: 0x0FFFFFFF},
        cluster_data={2: b"D" * layout.cluster_size_bytes},
    )[:-1]

    with pytest.raises(EOFError, match="cluster exceeds the disk image"):
        read_fat32_directory_data(disk_data, layout, 2)


def test_iter_fat32_short_directory_entries_yields_entries_in_order():
    first_entry = _build_short_directory_entry(
        raw_short_name=b"FIRST   JPG",
        first_cluster=2,
        file_size=100,
    )
    second_entry = _build_short_directory_entry(
        raw_short_name=b"SECOND  TXT",
        first_cluster=3,
        file_size=200,
    )

    results = tuple(
        iter_fat32_short_directory_entries(first_entry + second_entry)
    )

    assert tuple(entry.raw_short_name for entry in results) == (
        b"FIRST   JPG",
        b"SECOND  TXT",
    )


def test_iter_fat32_short_directory_entries_yields_deleted_short_entry():
    raw_name = bytes([FAT32_DELETED_ENTRY_MARKER]) + b"HOTO   JPG"
    directory_data = _build_short_directory_entry(raw_short_name=raw_name)

    results = tuple(iter_fat32_short_directory_entries(directory_data))

    assert len(results) == 1
    assert results[0].deleted is True


@pytest.mark.parametrize("attributes", [0x0F, 0x4F, 0x8F, 0xCF])
def test_iter_fat32_short_directory_entries_skips_long_name_record(
    attributes,
):
    long_name_record = _build_short_directory_entry(attributes=attributes)
    short_entry = _build_short_directory_entry(
        raw_short_name=b"PHOTO~1 JPG",
        first_cluster=2,
    )

    results = tuple(
        iter_fat32_short_directory_entries(long_name_record + short_entry)
    )

    assert tuple(entry.raw_short_name for entry in results) == (
        b"PHOTO~1 JPG",
    )


def test_iter_fat32_short_directory_entries_skips_deleted_lfn_record():
    deleted_lfn_name = (
        bytes([FAT32_DELETED_ENTRY_MARKER]) + b"LFN RECORD"
    )
    deleted_lfn = _build_short_directory_entry(
        raw_short_name=deleted_lfn_name,
        attributes=0x0F,
    )
    short_entry = _build_short_directory_entry(first_cluster=2)

    results = tuple(
        iter_fat32_short_directory_entries(deleted_lfn + short_entry)
    )

    assert len(results) == 1
    assert results[0].raw_short_name == b"PHOTO   JPG"


def test_iter_fat32_short_directory_entries_stops_at_end_marker():
    first_entry = _build_short_directory_entry(first_cluster=2)
    end_marker = bytes(32)
    invalid_trailing_entry = _build_short_directory_entry(first_cluster=1)

    results = tuple(
        iter_fat32_short_directory_entries(
            first_entry + end_marker + invalid_trailing_entry
        )
    )

    assert len(results) == 1
    assert results[0].first_cluster == 2


def test_iter_fat32_short_directory_entries_accepts_empty_data():
    assert tuple(iter_fat32_short_directory_entries(b"")) == ()


@pytest.mark.parametrize("directory_data", [b"A", b"A" * 31, b"A" * 33])
def test_iter_fat32_short_directory_entries_rejects_incomplete_entry(
    directory_data,
):
    with pytest.raises(EOFError, match="incomplete entry"):
        tuple(iter_fat32_short_directory_entries(directory_data))


def test_iter_fat32_short_directory_entries_propagates_parser_error():
    invalid_entry = _build_short_directory_entry(first_cluster=1)

    with pytest.raises(ValueError, match="invalid first cluster"):
        tuple(iter_fat32_short_directory_entries(invalid_entry))
