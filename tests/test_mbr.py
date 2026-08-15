import pytest

from src.phoenixFs.partition.mbr import (
    MbrPartitionEntry,
    find_fat32_partition_entries,
    get_partition_byte_range,
    parse_mbr_partition_table,
    partition_start_byte_offset,
)


def _build_mbr(
    entries: tuple[tuple[int, int, int, int], ...] = (),
) -> bytes:
    data = bytearray(512)

    for entry_index, boot_indicator, partition_type, start_lba, sector_count in (
        (index, *entry)
        for index, entry in enumerate(entries)
    ):
        entry_offset = 446 + entry_index * 16
        data[entry_offset] = boot_indicator
        data[entry_offset + 4] = partition_type
        data[entry_offset + 8 : entry_offset + 12] = start_lba.to_bytes(
            4,
            byteorder="little",
        )
        data[entry_offset + 12 : entry_offset + 16] = sector_count.to_bytes(
            4,
            byteorder="little",
        )

    data[510:512] = b"\x55\xAA"
    return bytes(data)


def test_parse_mbr_partition_table_reads_single_fat32_entry():
    data = _build_mbr(((0x80, 0x0C, 2048, 65536),))

    assert parse_mbr_partition_table(data) == (
        MbrPartitionEntry(
            entry_index=0,
            bootable=True,
            partition_type=0x0C,
            start_lba=2048,
            sector_count=65536,
        ),
    )


def test_parse_mbr_partition_table_preserves_table_indexes_around_empty_entry():
    data = _build_mbr(
        (
            (0x00, 0x0B, 2048, 65536),
            (0x00, 0x00, 0, 0),
            (0x00, 0x07, 67584, 100000),
        )
    )

    entries = parse_mbr_partition_table(data)

    assert tuple(entry.entry_index for entry in entries) == (0, 2)
    assert tuple(entry.partition_type for entry in entries) == (0x0B, 0x07)


def test_parse_mbr_partition_table_reads_populated_fourth_entry():
    data = _build_mbr(
        (
            (0x00, 0x00, 0, 0),
            (0x00, 0x00, 0, 0),
            (0x00, 0x00, 0, 0),
            (0x00, 0x0C, 2048, 65536),
        )
    )

    entry = parse_mbr_partition_table(data)[0]

    assert entry.entry_index == 3
    assert entry.partition_type == 0x0C


def test_parse_mbr_partition_table_returns_empty_tuple_for_empty_table():
    assert parse_mbr_partition_table(_build_mbr()) == ()


def test_parse_mbr_partition_table_treats_0x00_indicator_as_not_bootable():
    data = _build_mbr(((0x00, 0x0C, 2048, 65536),))

    assert parse_mbr_partition_table(data)[0].bootable is False


def test_parse_mbr_partition_table_rejects_nonstandard_boot_indicator():
    data = _build_mbr(((0x01, 0x0C, 2048, 65536),))

    with pytest.raises(ValueError, match="Invalid MBR boot indicator"):
        parse_mbr_partition_table(data)


def test_parse_mbr_partition_table_rejects_zero_type_with_nonzero_fields():
    data = _build_mbr(((0x00, 0x00, 2048, 65536),))

    with pytest.raises(ValueError, match="partition type must be non-zero"):
        parse_mbr_partition_table(data)


def test_parse_mbr_partition_table_rejects_zero_sector_count_for_used_entry():
    data = _build_mbr(((0x00, 0x0C, 2048, 0),))

    with pytest.raises(ValueError, match="sector count must be positive"):
        parse_mbr_partition_table(data)


def test_parse_mbr_partition_table_rejects_zero_start_lba_for_used_entry():
    data = _build_mbr(((0x00, 0x0C, 0, 65536),))

    with pytest.raises(ValueError, match="start LBA must be positive"):
        parse_mbr_partition_table(data)


def test_parse_mbr_partition_table_preserves_gpt_protective_entry():
    data = _build_mbr(((0x00, 0xEE, 1, 0xFFFFFFFF),))

    entry = parse_mbr_partition_table(data)[0]

    assert entry.partition_type == 0xEE
    assert entry.start_lba == 1


def test_parse_mbr_partition_table_rejects_truncated_data():
    with pytest.raises(EOFError, match="at least 512 bytes"):
        parse_mbr_partition_table(b"\x00" * 511)


def test_parse_mbr_partition_table_rejects_invalid_signature():
    data = bytearray(_build_mbr())
    data[510:512] = b"\x00\x00"

    with pytest.raises(ValueError, match="signature"):
        parse_mbr_partition_table(bytes(data))


def test_find_fat32_partition_entries_keeps_both_fat32_types_in_order():
    entries = parse_mbr_partition_table(
        _build_mbr(
            (
                (0x00, 0x0B, 2048, 65536),
                (0x00, 0x07, 67584, 100000),
                (0x00, 0x0C, 167584, 131072),
            )
        )
    )

    fat32_entries = find_fat32_partition_entries(entries)

    assert tuple(entry.entry_index for entry in fat32_entries) == (0, 2)
    assert tuple(entry.partition_type for entry in fat32_entries) == (0x0B, 0x0C)


def test_find_fat32_partition_entries_returns_empty_tuple_without_fat32():
    entries = parse_mbr_partition_table(
        _build_mbr(((0x00, 0x07, 2048, 65536),))
    )

    assert find_fat32_partition_entries(entries) == ()


def test_find_fat32_partition_entries_rejects_gpt_protective_mbr():
    entries = parse_mbr_partition_table(
        _build_mbr(((0x00, 0xEE, 1, 0xFFFFFFFF),))
    )

    with pytest.raises(ValueError, match="GPT partition tables are not supported"):
        find_fat32_partition_entries(entries)


@pytest.mark.parametrize(
    ("logical_sector_size", "expected_offset"),
    [
        (512, 1_048_576),
        (4096, 8_388_608),
    ],
)
def test_partition_start_byte_offset_converts_lba_to_bytes(
    logical_sector_size,
    expected_offset,
):
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=2048,
        sector_count=65536,
    )

    assert partition_start_byte_offset(entry, logical_sector_size) == expected_offset


@pytest.mark.parametrize("invalid_start_lba", [0, -1])
def test_partition_start_byte_offset_rejects_invalid_start_lba(
    invalid_start_lba,
):
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=invalid_start_lba,
        sector_count=65536,
    )

    with pytest.raises(ValueError, match="start LBA must be positive"):
        partition_start_byte_offset(entry, 512)


@pytest.mark.parametrize("invalid_sector_size", [0, -512])
def test_partition_start_byte_offset_rejects_invalid_sector_size(
    invalid_sector_size,
):
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=2048,
        sector_count=65536,
    )

    with pytest.raises(ValueError, match="sector size must be positive"):
        partition_start_byte_offset(entry, invalid_sector_size)


def test_get_partition_byte_range_uses_default_sector_size():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=2,
        sector_count=3,
    )

    assert get_partition_byte_range(entry, disk_size=4096) == (1024, 2560)


def test_get_partition_byte_range_supports_custom_sector_size():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=2,
        sector_count=3,
    )

    assert get_partition_byte_range(
        entry,
        disk_size=25_000,
        logical_sector_size=4096,
    ) == (8192, 20_480)


def test_get_partition_byte_range_allows_partition_to_end_at_disk_boundary():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0B,
        start_lba=1,
        sector_count=3,
    )

    assert get_partition_byte_range(entry, disk_size=2048) == (512, 2048)


def test_get_partition_byte_range_rejects_partition_beyond_disk_image():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=2,
        sector_count=3,
    )

    with pytest.raises(EOFError, match="exceeds the disk image size"):
        get_partition_byte_range(entry, disk_size=2559)


def test_get_partition_byte_range_rejects_negative_disk_size():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=1,
        sector_count=1,
    )

    with pytest.raises(ValueError, match="Disk size must not be negative"):
        get_partition_byte_range(entry, disk_size=-1)


@pytest.mark.parametrize("sector_count", [0, -1])
def test_get_partition_byte_range_rejects_invalid_sector_count(sector_count):
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=1,
        sector_count=sector_count,
    )

    with pytest.raises(ValueError, match="sector count must be positive"):
        get_partition_byte_range(entry, disk_size=4096)
