import re
from dataclasses import replace

import pytest

from src.phoenixFs.fragdrive.geometry import (
    Fat32ImageGeometry,
    calculate_fat32_image_geometry,
)
from src.phoenixFs.fragdrive.image_builder import build_mbr_sector
from src.phoenixFs.partition.mbr import (
    MbrPartitionEntry,
    parse_mbr_partition_table,
)


MBR_LBA_LIMIT = 0x1_0000_0000
MBR_PARTITION_TABLE_OFFSET = 446
MBR_PARTITION_ENTRY_SIZE = 16


def _exact_error(message: str) -> str:
    return rf"\A{re.escape(message)}\Z"


def _replace_partition_entry(
    geometry: Fat32ImageGeometry,
    **changes: object,
) -> Fat32ImageGeometry:
    return replace(
        geometry,
        partition_entry=replace(geometry.partition_entry, **changes),
    )


def test_build_mbr_sector_writes_exact_default_512_byte_layout():
    geometry = calculate_fat32_image_geometry()

    mbr_sector = build_mbr_sector(geometry)
    entry_offset = MBR_PARTITION_TABLE_OFFSET

    assert len(mbr_sector) == 512
    assert mbr_sector[:entry_offset] == bytes(entry_offset)
    assert mbr_sector[entry_offset] == 0x00
    assert mbr_sector[entry_offset + 1 : entry_offset + 4] == b"\x00" * 3
    assert mbr_sector[entry_offset + 4] == 0x0C
    assert mbr_sector[entry_offset + 5 : entry_offset + 8] == b"\x00" * 3
    assert mbr_sector[entry_offset + 8 : entry_offset + 12] == (
        2_048
    ).to_bytes(4, byteorder="little")
    assert mbr_sector[entry_offset + 12 : entry_offset + 16] == (
        525_386
    ).to_bytes(4, byteorder="little")
    assert mbr_sector[entry_offset + 16 : 510] == bytes(
        510 - entry_offset - MBR_PARTITION_ENTRY_SIZE
    )
    assert mbr_sector[510:512] == b"\x55\xAA"


def test_build_mbr_sector_default_entry_round_trips_through_mbr_parser():
    geometry = calculate_fat32_image_geometry()

    mbr_sector = build_mbr_sector(geometry)

    assert parse_mbr_partition_table(mbr_sector) == (
        geometry.partition_entry,
    )


def test_build_mbr_sector_returns_immutable_bytes():
    mbr_sector = build_mbr_sector(calculate_fat32_image_geometry())

    assert type(mbr_sector) is bytes


def test_build_mbr_sector_supports_4096_byte_logical_sectors():
    geometry = calculate_fat32_image_geometry(logical_sector_size=4_096)

    mbr_sector = build_mbr_sector(geometry)

    assert len(mbr_sector) == 4_096
    assert mbr_sector[510:512] == b"\x55\xAA"
    assert mbr_sector[512:] == bytes(4_096 - 512)
    assert parse_mbr_partition_table(mbr_sector) == (
        geometry.partition_entry,
    )


@pytest.mark.parametrize("entry_index", [0, 1, 2, 3])
def test_build_mbr_sector_writes_each_supported_partition_entry_index(
    entry_index,
):
    geometry = _replace_partition_entry(
        calculate_fat32_image_geometry(),
        entry_index=entry_index,
    )

    mbr_sector = build_mbr_sector(geometry)
    entry_offset = (
        MBR_PARTITION_TABLE_OFFSET
        + entry_index * MBR_PARTITION_ENTRY_SIZE
    )

    assert mbr_sector[entry_offset + 4] == 0x0C
    assert mbr_sector[entry_offset + 8 : entry_offset + 12] == (
        geometry.partition_entry.start_lba.to_bytes(4, byteorder="little")
    )
    assert mbr_sector[entry_offset + 12 : entry_offset + 16] == (
        geometry.partition_entry.sector_count.to_bytes(4, byteorder="little")
    )
    assert parse_mbr_partition_table(mbr_sector) == (
        geometry.partition_entry,
    )


@pytest.mark.parametrize(
    ("bootable", "expected_indicator"),
    [(False, 0x00), (True, 0x80)],
)
def test_build_mbr_sector_serializes_both_bootable_states(
    bootable,
    expected_indicator,
):
    geometry = _replace_partition_entry(
        calculate_fat32_image_geometry(),
        bootable=bootable,
    )

    mbr_sector = build_mbr_sector(geometry)

    assert mbr_sector[MBR_PARTITION_TABLE_OFFSET] == expected_indicator
    assert parse_mbr_partition_table(mbr_sector)[0].bootable is bootable


@pytest.mark.parametrize("partition_type", [0x0B, 0x0C])
def test_build_mbr_sector_supports_both_fat32_partition_types(
    partition_type,
):
    geometry = _replace_partition_entry(
        calculate_fat32_image_geometry(),
        partition_type=partition_type,
    )

    mbr_sector = build_mbr_sector(geometry)

    assert mbr_sector[MBR_PARTITION_TABLE_OFFSET + 4] == partition_type
    assert parse_mbr_partition_table(mbr_sector) == (
        geometry.partition_entry,
    )


def test_build_mbr_sector_rejects_invalid_logical_sector_size():
    geometry = replace(
        calculate_fat32_image_geometry(),
        logical_sector_size=1_024,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "Logical sector size must be 512 or 4096 bytes."
        ),
    ):
        build_mbr_sector(geometry)


@pytest.mark.parametrize("entry_index", [-1, 4])
def test_build_mbr_sector_rejects_partition_entry_index_outside_table(
    entry_index,
):
    geometry = _replace_partition_entry(
        calculate_fat32_image_geometry(),
        entry_index=entry_index,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "MBR partition entry index must be between 0 and 3."
        ),
    ):
        build_mbr_sector(geometry)


def test_build_mbr_sector_rejects_non_fat32_partition_type():
    geometry = _replace_partition_entry(
        calculate_fat32_image_geometry(),
        partition_type=0x07,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("Partition type is not supported as FAT32."),
    ):
        build_mbr_sector(geometry)


@pytest.mark.parametrize("start_lba", [0, -1])
def test_build_mbr_sector_rejects_nonpositive_partition_start_lba(
    start_lba,
):
    geometry = _replace_partition_entry(
        calculate_fat32_image_geometry(),
        start_lba=start_lba,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("Partition start LBA must be positive."),
    ):
        build_mbr_sector(geometry)


def test_build_mbr_sector_rejects_partition_start_lba_above_u32():
    geometry = _replace_partition_entry(
        calculate_fat32_image_geometry(),
        start_lba=MBR_LBA_LIMIT,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "Partition start LBA exceeds the MBR field size."
        ),
    ):
        build_mbr_sector(geometry)


@pytest.mark.parametrize("sector_count", [0, -1])
def test_build_mbr_sector_rejects_nonpositive_partition_sector_count(
    sector_count,
):
    geometry = _replace_partition_entry(
        calculate_fat32_image_geometry(),
        sector_count=sector_count,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("Partition sector count must be positive."),
    ):
        build_mbr_sector(geometry)


def test_build_mbr_sector_rejects_partition_sector_count_above_u32():
    geometry = _replace_partition_entry(
        calculate_fat32_image_geometry(),
        sector_count=MBR_LBA_LIMIT,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "Partition sector count exceeds the MBR field size."
        ),
    ):
        build_mbr_sector(geometry)


def test_build_mbr_sector_rejects_partition_end_lba_overflow():
    geometry = calculate_fat32_image_geometry()
    geometry = _replace_partition_entry(
        geometry,
        start_lba=0xFFFFFFFF,
        sector_count=2,
    )
    geometry = replace(
        geometry,
        disk_size_bytes=(MBR_LBA_LIMIT + 1) * 512,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "Partition end LBA exceeds the MBR address space."
        ),
    ):
        build_mbr_sector(geometry)


def test_build_mbr_sector_rejects_partition_beyond_generated_disk_size():
    geometry = calculate_fat32_image_geometry()
    geometry = replace(
        geometry,
        disk_size_bytes=geometry.disk_size_bytes - 1,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("MBR partition exceeds the generated disk size."),
    ):
        build_mbr_sector(geometry)


def test_build_mbr_sector_accepts_partition_ending_at_mbr_lba_limit():
    geometry = calculate_fat32_image_geometry()
    geometry = _replace_partition_entry(
        geometry,
        start_lba=0xFFFFFFFF,
        sector_count=1,
    )
    geometry = replace(
        geometry,
        disk_size_bytes=MBR_LBA_LIMIT * geometry.logical_sector_size,
    )

    mbr_sector = build_mbr_sector(geometry)

    assert parse_mbr_partition_table(mbr_sector) == (
        MbrPartitionEntry(
            entry_index=0,
            bootable=False,
            partition_type=0x0C,
            start_lba=0xFFFFFFFF,
            sector_count=1,
        ),
    )


def test_build_mbr_sector_accepts_partition_ending_at_disk_boundary():
    geometry = calculate_fat32_image_geometry()

    partition_end_byte_offset = (
        geometry.partition_entry.start_lba
        + geometry.partition_entry.sector_count
    ) * geometry.logical_sector_size

    assert partition_end_byte_offset == geometry.disk_size_bytes
    assert build_mbr_sector(geometry)[510:512] == b"\x55\xAA"
