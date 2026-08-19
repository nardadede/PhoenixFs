import inspect
import re
from dataclasses import replace

import pytest

from src.phoenixFs.fat32.boot_sector import parse_fat32_boot_sector
from src.phoenixFs.fat32.fat import (
    read_fat32_cluster_chain,
    read_fat32_entry,
)
from src.phoenixFs.fragdrive.geometry import (
    Fat32ImageGeometry,
    calculate_fat32_image_geometry,
)
from src.phoenixFs.fragdrive.image_builder import (
    build_fat32_boot_sector,
    build_fat32_fsinfo_sector,
    build_initial_fat32_table,
    build_mbr_sector,
)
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


def _replace_boot_sector(
    geometry: Fat32ImageGeometry,
    **changes: object,
) -> Fat32ImageGeometry:
    return replace(
        geometry,
        boot_sector=replace(geometry.boot_sector, **changes),
    )


def _replace_layout(
    geometry: Fat32ImageGeometry,
    **changes: object,
) -> Fat32ImageGeometry:
    return replace(
        geometry,
        layout=replace(geometry.layout, **changes),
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


def test_build_fat32_boot_sector_writes_exact_default_layout():
    geometry = calculate_fat32_image_geometry()
    boot = geometry.boot_sector

    sector = build_fat32_boot_sector(geometry)

    assert len(sector) == boot.bytes_per_sector
    assert sector[0:3] == b"\xEB\x58\x90"
    assert sector[3:11] == b"PHOENIX "
    assert sector[11:13] == boot.bytes_per_sector.to_bytes(
        2,
        byteorder="little",
    )
    assert sector[13] == boot.sectors_per_cluster
    assert sector[14:16] == boot.reserved_sector_count.to_bytes(
        2,
        byteorder="little",
    )
    assert sector[16] == boot.fat_count
    assert sector[17:19] == b"\x00\x00"
    assert sector[19:21] == b"\x00\x00"
    assert sector[21] == 0xF8
    assert sector[22:24] == b"\x00\x00"
    assert sector[24:26] == (63).to_bytes(2, byteorder="little")
    assert sector[26:28] == (255).to_bytes(2, byteorder="little")
    assert sector[28:32] == geometry.partition_entry.start_lba.to_bytes(
        4,
        byteorder="little",
    )
    assert sector[32:36] == boot.total_sectors.to_bytes(
        4,
        byteorder="little",
    )
    assert sector[36:40] == boot.sectors_per_fat.to_bytes(
        4,
        byteorder="little",
    )
    assert sector[40:42] == b"\x00\x00"
    assert sector[42:44] == b"\x00\x00"
    assert sector[44:48] == boot.root_directory_cluster.to_bytes(
        4,
        byteorder="little",
    )
    assert sector[48:50] == (1).to_bytes(2, byteorder="little")
    assert sector[50:52] == (6).to_bytes(2, byteorder="little")
    assert sector[52:64] == bytes(12)
    assert sector[64] == 0x80
    assert sector[65] == 0x00
    assert sector[66] == 0x29
    assert sector[67:71] == (0x53464850).to_bytes(
        4,
        byteorder="little",
    )
    assert sector[71:82] == b"PHOENIXFS  "
    assert sector[82:90] == b"FAT32   "
    assert sector[90:510] == bytes(420)
    assert sector[510:512] == b"\x55\xAA"


def test_build_fat32_boot_sector_round_trips_through_boot_parser():
    geometry = calculate_fat32_image_geometry()

    sector = build_fat32_boot_sector(geometry)

    assert parse_fat32_boot_sector(sector) == geometry.boot_sector


def test_build_fat32_boot_sector_returns_immutable_bytes():
    sector = build_fat32_boot_sector(calculate_fat32_image_geometry())

    assert type(sector) is bytes


@pytest.mark.parametrize("bytes_per_sector", [512, 1_024, 2_048, 4_096])
def test_build_fat32_boot_sector_supports_all_fat32_sector_sizes(
    bytes_per_sector,
):
    geometry = calculate_fat32_image_geometry(
        bytes_per_sector=bytes_per_sector,
        sectors_per_cluster=1,
    )

    sector = build_fat32_boot_sector(geometry)

    assert len(sector) == bytes_per_sector
    assert sector[11:13] == bytes_per_sector.to_bytes(
        2,
        byteorder="little",
    )
    assert sector[510:512] == b"\x55\xAA"
    assert sector[512:] == bytes(bytes_per_sector - 512)
    assert parse_fat32_boot_sector(sector) == geometry.boot_sector


@pytest.mark.parametrize("fat_count", [1, 2])
def test_build_fat32_boot_sector_supports_one_or_two_fats(fat_count):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        fat_count=fat_count,
    )

    sector = build_fat32_boot_sector(geometry)

    assert sector[16] == fat_count
    assert parse_fat32_boot_sector(sector) == geometry.boot_sector


@pytest.mark.parametrize("bytes_per_sector", [0, 256, 8_192])
def test_build_fat32_boot_sector_rejects_invalid_bytes_per_sector(
    bytes_per_sector,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        bytes_per_sector=bytes_per_sector,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("Invalid bytes per sector."),
    ):
        build_fat32_boot_sector(geometry)


@pytest.mark.parametrize("sectors_per_cluster", [0, 3, 255])
def test_build_fat32_boot_sector_rejects_invalid_sectors_per_cluster(
    sectors_per_cluster,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        sectors_per_cluster=sectors_per_cluster,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("Invalid sectors per cluster."),
    ):
        build_fat32_boot_sector(geometry)


@pytest.mark.parametrize(
    ("bytes_per_sector", "sectors_per_cluster"),
    [(512, 128), (1_024, 64), (2_048, 32), (4_096, 16)],
)
def test_build_fat32_boot_sector_rejects_cluster_larger_than_32_kib(
    bytes_per_sector,
    sectors_per_cluster,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        bytes_per_sector=bytes_per_sector,
        sectors_per_cluster=sectors_per_cluster,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 cluster size must not exceed 32768 bytes."
        ),
    ):
        build_fat32_boot_sector(geometry)


@pytest.mark.parametrize("reserved_sector_count", [0, 1, 6])
def test_build_fat32_boot_sector_rejects_too_few_reserved_sectors(
    reserved_sector_count,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        reserved_sector_count=reserved_sector_count,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 reserved sector count must be at least 7."
        ),
    ):
        build_fat32_boot_sector(geometry)


@pytest.mark.parametrize("fat_count", [0, 3, 255])
def test_build_fat32_boot_sector_rejects_invalid_fat_count(fat_count):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        fat_count=fat_count,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("FAT count must be 1 or 2."),
    ):
        build_fat32_boot_sector(geometry)


@pytest.mark.parametrize("total_sectors", [0, -1])
def test_build_fat32_boot_sector_rejects_nonpositive_total_sectors(
    total_sectors,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        total_sectors=total_sectors,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 total sector count must be positive."),
    ):
        build_fat32_boot_sector(geometry)


def test_build_fat32_boot_sector_rejects_total_sectors_above_u32():
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        total_sectors=MBR_LBA_LIMIT,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 total sector count exceeds the 32-bit field size."
        ),
    ):
        build_fat32_boot_sector(geometry)


@pytest.mark.parametrize("sectors_per_fat", [0, -1])
def test_build_fat32_boot_sector_rejects_nonpositive_sectors_per_fat(
    sectors_per_fat,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        sectors_per_fat=sectors_per_fat,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 sectors per FAT must be positive."),
    ):
        build_fat32_boot_sector(geometry)


def test_build_fat32_boot_sector_rejects_sectors_per_fat_above_u32():
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        sectors_per_fat=MBR_LBA_LIMIT,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 sectors per FAT exceeds the 32-bit field size."
        ),
    ):
        build_fat32_boot_sector(geometry)


@pytest.mark.parametrize("root_directory_cluster", [0, 1, -1])
def test_build_fat32_boot_sector_rejects_root_cluster_below_two(
    root_directory_cluster,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        root_directory_cluster=root_directory_cluster,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 root directory cluster must be at least 2."
        ),
    ):
        build_fat32_boot_sector(geometry)


@pytest.mark.parametrize("start_lba", [0, -1])
def test_build_fat32_boot_sector_rejects_nonpositive_partition_start_lba(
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
        build_fat32_boot_sector(geometry)


def test_build_fat32_boot_sector_rejects_hidden_sector_count_above_u32():
    geometry = _replace_partition_entry(
        calculate_fat32_image_geometry(),
        start_lba=MBR_LBA_LIMIT,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 hidden sector count exceeds the 32-bit field size."
        ),
    ):
        build_fat32_boot_sector(geometry)


def test_build_fat32_fsinfo_sector_has_geometry_only_signature():
    parameters = inspect.signature(
        build_fat32_fsinfo_sector
    ).parameters

    assert tuple(parameters) == ("geometry",)


@pytest.mark.parametrize("bytes_per_sector", [512, 1_024, 2_048, 4_096])
def test_build_fat32_fsinfo_sector_writes_exact_layout_for_all_sector_sizes(
    bytes_per_sector,
):
    geometry = calculate_fat32_image_geometry(
        bytes_per_sector=bytes_per_sector,
        sectors_per_cluster=1,
    )
    expected = bytearray(bytes_per_sector)
    expected[0:4] = (0x41615252).to_bytes(4, byteorder="little")
    expected[484:488] = (0x61417272).to_bytes(
        4,
        byteorder="little",
    )
    expected[488:492] = (0xFFFFFFFF).to_bytes(
        4,
        byteorder="little",
    )
    expected[492:496] = (0xFFFFFFFF).to_bytes(
        4,
        byteorder="little",
    )
    expected[508:512] = (0xAA550000).to_bytes(
        4,
        byteorder="little",
    )

    sector = build_fat32_fsinfo_sector(geometry)

    assert type(sector) is bytes
    assert len(sector) == bytes_per_sector
    assert sector == bytes(expected)
    assert sector[512:] == bytes(bytes_per_sector - 512)


def test_build_fat32_fsinfo_sector_uses_unknown_free_cluster_hints():
    sector = build_fat32_fsinfo_sector(
        calculate_fat32_image_geometry()
    )

    assert int.from_bytes(sector[488:492], byteorder="little") == 0xFFFFFFFF
    assert int.from_bytes(sector[492:496], byteorder="little") == 0xFFFFFFFF


@pytest.mark.parametrize("bytes_per_sector", [0, 256, 8_192])
def test_build_fat32_fsinfo_sector_rejects_invalid_bytes_per_sector(
    bytes_per_sector,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        bytes_per_sector=bytes_per_sector,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("Invalid bytes per sector."),
    ):
        build_fat32_fsinfo_sector(geometry)


@pytest.mark.parametrize("reserved_sector_count", [-1, 0, 1])
def test_build_fat32_fsinfo_sector_rejects_missing_fsinfo_reserved_sector(
    reserved_sector_count,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        reserved_sector_count=reserved_sector_count,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 reserved sector count must include sector 1 for FSInfo."
        ),
    ):
        build_fat32_fsinfo_sector(geometry)


def test_build_initial_fat32_table_has_geometry_only_signature():
    parameters = inspect.signature(
        build_initial_fat32_table
    ).parameters

    assert tuple(parameters) == ("geometry",)


def test_build_initial_fat32_table_writes_exact_default_layout():
    geometry = calculate_fat32_image_geometry()
    boot = geometry.boot_sector
    layout = geometry.layout
    fat_size_bytes = boot.sectors_per_fat * boot.bytes_per_sector
    expected = bytearray(fat_size_bytes)
    expected[0:4] = (0x0FFFFFF8).to_bytes(4, byteorder="little")
    expected[4:8] = (0x0FFFFFFF).to_bytes(4, byteorder="little")
    root_entry_offset = boot.root_directory_cluster * 4
    expected[root_entry_offset : root_entry_offset + 4] = (
        0x0FFFFFFF
    ).to_bytes(4, byteorder="little")

    fat_table = build_initial_fat32_table(geometry)

    assert type(fat_table) is bytes
    assert len(fat_table) == fat_size_bytes
    assert fat_table == bytes(expected)
    valid_entries_end = (layout.data_cluster_count + 2) * 4
    assert fat_table[valid_entries_end:] == bytes(
        fat_size_bytes - valid_entries_end
    )


@pytest.mark.parametrize("bytes_per_sector", [512, 1_024, 2_048, 4_096])
def test_build_initial_fat32_table_supports_all_fat32_sector_sizes(
    bytes_per_sector,
):
    geometry = calculate_fat32_image_geometry(
        bytes_per_sector=bytes_per_sector,
        sectors_per_cluster=1,
    )
    boot = geometry.boot_sector
    layout = geometry.layout

    fat_table = build_initial_fat32_table(geometry)

    assert type(fat_table) is bytes
    assert len(fat_table) == boot.sectors_per_fat * bytes_per_sector
    assert fat_table[0:4] == b"\xF8\xFF\xFF\x0F"
    assert fat_table[4:8] == b"\xFF\xFF\xFF\x0F"
    root_entry_offset = boot.root_directory_cluster * 4
    assert fat_table[root_entry_offset : root_entry_offset + 4] == (
        b"\xFF\xFF\xFF\x0F"
    )
    valid_entries_end = (layout.data_cluster_count + 2) * 4
    assert fat_table[valid_entries_end:] == bytes(
        len(fat_table) - valid_entries_end
    )


def test_build_initial_fat32_table_supports_nondefault_root_cluster():
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        root_directory_cluster=7,
    )

    fat_table = build_initial_fat32_table(geometry)
    disk_data = bytes(geometry.layout.fat_start_byte_offset) + fat_table

    assert read_fat32_entry(
        disk_data,
        geometry.layout,
        cluster_number=2,
    ) == 0
    assert read_fat32_entry(
        disk_data,
        geometry.layout,
        cluster_number=7,
    ) == 0x0FFFFFFF
    assert read_fat32_cluster_chain(
        disk_data,
        geometry.layout,
        first_cluster=7,
    ) == (7,)


def test_build_initial_fat32_table_accepts_last_data_cluster_as_root():
    geometry = calculate_fat32_image_geometry()
    last_cluster = geometry.layout.data_cluster_count + 1
    geometry = _replace_boot_sector(
        geometry,
        root_directory_cluster=last_cluster,
    )

    fat_table = build_initial_fat32_table(geometry)

    last_entry_offset = last_cluster * 4
    assert fat_table[last_entry_offset : last_entry_offset + 4] == (
        0x0FFFFFFF
    ).to_bytes(4, byteorder="little")


@pytest.mark.parametrize("bytes_per_sector", [0, 256, 8_192])
def test_build_initial_fat32_table_rejects_invalid_bytes_per_sector(
    bytes_per_sector,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        bytes_per_sector=bytes_per_sector,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("Invalid bytes per sector."),
    ):
        build_initial_fat32_table(geometry)


@pytest.mark.parametrize("sectors_per_fat", [0, -1])
def test_build_initial_fat32_table_rejects_nonpositive_sectors_per_fat(
    sectors_per_fat,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        sectors_per_fat=sectors_per_fat,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 sectors per FAT must be positive."),
    ):
        build_initial_fat32_table(geometry)


@pytest.mark.parametrize("data_cluster_count", [0, -1])
def test_build_initial_fat32_table_rejects_nonpositive_data_cluster_count(
    data_cluster_count,
):
    geometry = _replace_layout(
        calculate_fat32_image_geometry(),
        data_cluster_count=data_cluster_count,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 data cluster count must be positive."
        ),
    ):
        build_initial_fat32_table(geometry)


def test_build_initial_fat32_table_rejects_insufficient_entry_capacity():
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        sectors_per_fat=1,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 table is too small for the data cluster count."
        ),
    ):
        build_initial_fat32_table(geometry)


@pytest.mark.parametrize("root_directory_cluster", [-1, 0, 1])
def test_build_initial_fat32_table_rejects_root_cluster_below_two(
    root_directory_cluster,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        root_directory_cluster=root_directory_cluster,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 root directory cluster must be at least 2."
        ),
    ):
        build_initial_fat32_table(geometry)


def test_build_initial_fat32_table_rejects_root_cluster_after_data_region():
    geometry = calculate_fat32_image_geometry()
    geometry = _replace_boot_sector(
        geometry,
        root_directory_cluster=geometry.layout.data_cluster_count + 2,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 root directory cluster is outside the data region."
        ),
    ):
        build_initial_fat32_table(geometry)
