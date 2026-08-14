import pytest

from src.phoenixFs.partition.mbr import (
    MbrPartitionEntry,
    parse_mbr_partition_table,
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


def test_parse_mbr_partition_table_returns_empty_tuple_for_empty_table():
    assert parse_mbr_partition_table(_build_mbr()) == ()


@pytest.mark.parametrize(
    "entry",
    [
        (0x00, 0x00, 2048, 65536),
        (0x00, 0x0C, 2048, 0),
    ],
)
def test_parse_mbr_partition_table_ignores_empty_entries(entry):
    assert parse_mbr_partition_table(_build_mbr((entry,))) == ()


def test_parse_mbr_partition_table_treats_non_0x80_indicator_as_not_bootable():
    data = _build_mbr(((0x01, 0x0C, 2048, 65536),))

    assert parse_mbr_partition_table(data)[0].bootable is False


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
