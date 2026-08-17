from dataclasses import FrozenInstanceError

import pytest

from src.phoenixFs.fat32.boot_sector import (
    Fat32BootSector,
    parse_fat32_boot_sector,
)
from src.phoenixFs.fat32.layout import (
    Fat32Layout,
    calculate_fat32_layout,
)
from src.phoenixFs.fragdrive import geometry as geometry_module
from src.phoenixFs.fragdrive.geometry import (
    Fat32ImageGeometry,
    calculate_fat32_image_geometry,
)
from src.phoenixFs.partition.mbr import (
    MbrPartitionEntry,
    get_partition_byte_range,
    parse_mbr_partition_table,
)


FAT32_MINIMUM_DATA_CLUSTER_COUNT = 65_525
FAT32_MAXIMUM_DATA_CLUSTER_COUNT = 0x0FFFFFEE
MBR_LBA_LIMIT = 0x1_0000_0000


def _serialize_mbr_entry(entry: MbrPartitionEntry) -> bytes:
    data = bytearray(512)
    entry_offset = 446 + entry.entry_index * 16
    data[entry_offset] = 0x80 if entry.bootable else 0x00
    data[entry_offset + 4] = entry.partition_type
    data[entry_offset + 8 : entry_offset + 12] = entry.start_lba.to_bytes(
        4,
        byteorder="little",
    )
    data[entry_offset + 12 : entry_offset + 16] = entry.sector_count.to_bytes(
        4,
        byteorder="little",
    )
    data[510:512] = b"\x55\xAA"
    return bytes(data)


def _serialize_fat32_boot_sector(boot_sector: Fat32BootSector) -> bytes:
    data = bytearray(512)
    data[11:13] = boot_sector.bytes_per_sector.to_bytes(2, byteorder="little")
    data[13] = boot_sector.sectors_per_cluster
    data[14:16] = boot_sector.reserved_sector_count.to_bytes(
        2,
        byteorder="little",
    )
    data[16] = boot_sector.fat_count
    data[17:19] = (0).to_bytes(2, byteorder="little")
    data[19:21] = (0).to_bytes(2, byteorder="little")
    data[22:24] = (0).to_bytes(2, byteorder="little")
    data[32:36] = boot_sector.total_sectors.to_bytes(4, byteorder="little")
    data[36:40] = boot_sector.sectors_per_fat.to_bytes(4, byteorder="little")
    data[42:44] = (0).to_bytes(2, byteorder="little")
    data[44:48] = boot_sector.root_directory_cluster.to_bytes(
        4,
        byteorder="little",
    )
    data[510:512] = b"\x55\xAA"
    return bytes(data)


def test_calculate_fat32_image_geometry_returns_exact_default_geometry():
    geometry = calculate_fat32_image_geometry()

    assert geometry == Fat32ImageGeometry(
        logical_sector_size=512,
        partition_entry=MbrPartitionEntry(
            entry_index=0,
            bootable=False,
            partition_type=0x0C,
            start_lba=2_048,
            sector_count=525_386,
        ),
        boot_sector=Fat32BootSector(
            bytes_per_sector=512,
            sectors_per_cluster=8,
            reserved_sector_count=32,
            fat_count=2,
            total_sectors=525_386,
            sectors_per_fat=513,
            root_directory_cluster=2,
        ),
        layout=Fat32Layout(
            volume_start_byte_offset=1_048_576,
            fat_start_byte_offset=1_064_960,
            data_start_byte_offset=1_590_272,
            cluster_size_bytes=4_096,
            data_cluster_count=65_541,
        ),
        volume_size_bytes=268_997_632,
        partition_size_bytes=268_997_632,
        disk_size_bytes=270_046_208,
    )


def test_fat32_image_geometry_is_frozen_and_slotted():
    geometry = calculate_fat32_image_geometry()

    with pytest.raises(FrozenInstanceError):
        geometry.disk_size_bytes = 0

    assert not hasattr(geometry, "__dict__")


def test_calculate_fat32_image_geometry_accepts_minimum_cluster_count():
    geometry = calculate_fat32_image_geometry(
        data_cluster_count=FAT32_MINIMUM_DATA_CLUSTER_COUNT,
    )

    assert geometry.layout.data_cluster_count == FAT32_MINIMUM_DATA_CLUSTER_COUNT
    assert geometry.boot_sector.sectors_per_fat == 512


def test_calculate_fat32_image_geometry_accepts_maximum_cluster_count():
    geometry = calculate_fat32_image_geometry(
        data_cluster_count=FAT32_MAXIMUM_DATA_CLUSTER_COUNT,
        bytes_per_sector=4_096,
        sectors_per_cluster=1,
        logical_sector_size=4_096,
    )

    assert geometry.layout.data_cluster_count == FAT32_MAXIMUM_DATA_CLUSTER_COUNT
    assert geometry.boot_sector.sectors_per_fat == 262_144
    assert geometry.partition_entry.sector_count == 268_959_758


@pytest.mark.parametrize("bytes_per_sector", [512, 1_024, 2_048, 4_096])
def test_calculate_fat32_image_geometry_accepts_supported_sector_sizes(
    bytes_per_sector,
):
    geometry = calculate_fat32_image_geometry(
        data_cluster_count=FAT32_MINIMUM_DATA_CLUSTER_COUNT,
        bytes_per_sector=bytes_per_sector,
        sectors_per_cluster=1,
        logical_sector_size=4_096,
    )

    assert geometry.boot_sector.bytes_per_sector == bytes_per_sector
    assert geometry.layout.cluster_size_bytes == bytes_per_sector


@pytest.mark.parametrize("sectors_per_cluster", [1, 2, 4, 8, 16, 32, 64])
def test_calculate_fat32_image_geometry_accepts_supported_cluster_sector_counts(
    sectors_per_cluster,
):
    geometry = calculate_fat32_image_geometry(
        data_cluster_count=FAT32_MINIMUM_DATA_CLUSTER_COUNT,
        bytes_per_sector=512,
        sectors_per_cluster=sectors_per_cluster,
        logical_sector_size=4_096,
    )

    assert geometry.boot_sector.sectors_per_cluster == sectors_per_cluster
    assert geometry.layout.cluster_size_bytes == 512 * sectors_per_cluster


@pytest.mark.parametrize(
    ("bytes_per_sector", "sectors_per_cluster"),
    [
        (512, 64),
        (1_024, 32),
        (2_048, 16),
        (4_096, 8),
    ],
)
def test_calculate_fat32_image_geometry_accepts_exact_32_kib_cluster_size(
    bytes_per_sector,
    sectors_per_cluster,
):
    geometry = calculate_fat32_image_geometry(
        data_cluster_count=FAT32_MINIMUM_DATA_CLUSTER_COUNT,
        bytes_per_sector=bytes_per_sector,
        sectors_per_cluster=sectors_per_cluster,
        logical_sector_size=4_096,
    )

    assert geometry.layout.cluster_size_bytes == 32_768


@pytest.mark.parametrize("logical_sector_size", [512, 4_096])
def test_calculate_fat32_image_geometry_accepts_supported_logical_sector_sizes(
    logical_sector_size,
):
    geometry = calculate_fat32_image_geometry(
        logical_sector_size=logical_sector_size,
    )

    assert geometry.logical_sector_size == logical_sector_size
    assert geometry.layout.volume_start_byte_offset == (
        geometry.partition_entry.start_lba * logical_sector_size
    )
    assert geometry.partition_size_bytes % logical_sector_size == 0


def test_calculate_fat32_image_geometry_rounds_partition_size_up_to_lba():
    geometry = calculate_fat32_image_geometry(logical_sector_size=4_096)

    assert geometry.partition_size_bytes >= geometry.volume_size_bytes
    assert (
        geometry.partition_size_bytes - geometry.volume_size_bytes
        < geometry.logical_sector_size
    )
    assert geometry.partition_entry.sector_count == 65_674


def test_calculate_fat32_image_geometry_accepts_partition_start_at_lba_one():
    geometry = calculate_fat32_image_geometry(partition_start_lba=1)

    assert geometry.partition_entry.start_lba == 1
    assert geometry.layout.volume_start_byte_offset == 512


def test_calculate_fat32_image_geometry_accepts_partition_ending_at_lba_limit():
    default_sector_count = calculate_fat32_image_geometry().partition_entry.sector_count
    last_start_lba = MBR_LBA_LIMIT - default_sector_count

    geometry = calculate_fat32_image_geometry(
        partition_start_lba=last_start_lba,
    )

    assert (
        geometry.partition_entry.start_lba
        + geometry.partition_entry.sector_count
        == MBR_LBA_LIMIT
    )
    assert geometry.disk_size_bytes == MBR_LBA_LIMIT * 512


@pytest.mark.parametrize(
    "data_cluster_count",
    [FAT32_MINIMUM_DATA_CLUSTER_COUNT - 1, 0, -1],
)
def test_calculate_fat32_image_geometry_rejects_cluster_count_below_minimum(
    data_cluster_count,
):
    with pytest.raises(ValueError, match="below the supported minimum"):
        calculate_fat32_image_geometry(data_cluster_count=data_cluster_count)


def test_calculate_fat32_image_geometry_rejects_cluster_count_above_maximum():
    with pytest.raises(ValueError, match="exceeds the supported maximum"):
        calculate_fat32_image_geometry(
            data_cluster_count=FAT32_MAXIMUM_DATA_CLUSTER_COUNT + 1,
        )


@pytest.mark.parametrize("bytes_per_sector", [0, 256, 8_192])
def test_calculate_fat32_image_geometry_rejects_invalid_sector_size(
    bytes_per_sector,
):
    with pytest.raises(ValueError, match="Invalid bytes per sector"):
        calculate_fat32_image_geometry(bytes_per_sector=bytes_per_sector)


@pytest.mark.parametrize("sectors_per_cluster", [0, 3, 256])
def test_calculate_fat32_image_geometry_rejects_invalid_cluster_sector_count(
    sectors_per_cluster,
):
    with pytest.raises(ValueError, match="Invalid sectors per cluster"):
        calculate_fat32_image_geometry(sectors_per_cluster=sectors_per_cluster)


@pytest.mark.parametrize(
    ("bytes_per_sector", "sectors_per_cluster"),
    [
        (512, 128),
        (1_024, 64),
        (2_048, 32),
        (4_096, 16),
    ],
)
def test_calculate_fat32_image_geometry_rejects_cluster_above_32_kib(
    bytes_per_sector,
    sectors_per_cluster,
):
    with pytest.raises(ValueError, match="must not exceed 32768 bytes"):
        calculate_fat32_image_geometry(
            bytes_per_sector=bytes_per_sector,
            sectors_per_cluster=sectors_per_cluster,
        )


@pytest.mark.parametrize("logical_sector_size", [0, 1_024, 8_192])
def test_calculate_fat32_image_geometry_rejects_invalid_logical_sector_size(
    logical_sector_size,
):
    with pytest.raises(ValueError, match="must be 512 or 4096 bytes"):
        calculate_fat32_image_geometry(
            logical_sector_size=logical_sector_size,
        )


@pytest.mark.parametrize("partition_start_lba", [0, -1])
def test_calculate_fat32_image_geometry_rejects_nonpositive_partition_start(
    partition_start_lba,
):
    with pytest.raises(ValueError, match="start LBA must be positive"):
        calculate_fat32_image_geometry(
            partition_start_lba=partition_start_lba,
        )


def test_calculate_fat32_image_geometry_rejects_partition_start_above_u32():
    with pytest.raises(ValueError, match="start LBA exceeds the MBR field size"):
        calculate_fat32_image_geometry(partition_start_lba=MBR_LBA_LIMIT)


def test_calculate_fat32_image_geometry_rejects_total_sector_overflow():
    with pytest.raises(ValueError, match="total sector count exceeds"):
        calculate_fat32_image_geometry(
            data_cluster_count=FAT32_MAXIMUM_DATA_CLUSTER_COUNT,
            bytes_per_sector=2_048,
            sectors_per_cluster=16,
            logical_sector_size=4_096,
        )


def test_calculate_fat32_image_geometry_rejects_partition_sector_overflow():
    with pytest.raises(ValueError, match="Partition sector count exceeds"):
        calculate_fat32_image_geometry(
            data_cluster_count=FAT32_MAXIMUM_DATA_CLUSTER_COUNT,
            bytes_per_sector=4_096,
            sectors_per_cluster=2,
            logical_sector_size=512,
        )


def test_calculate_fat32_image_geometry_rejects_partition_end_overflow():
    default_sector_count = calculate_fat32_image_geometry().partition_entry.sector_count
    overflowing_start_lba = MBR_LBA_LIMIT - default_sector_count + 1

    with pytest.raises(ValueError, match="end LBA exceeds"):
        calculate_fat32_image_geometry(
            partition_start_lba=overflowing_start_lba,
        )


def test_calculate_fat32_image_geometry_rejects_layout_count_mismatch(
    monkeypatch,
):
    def return_mismatched_layout(
        boot_sector,
        volume_start_byte_offset,
    ):
        return Fat32Layout(
            volume_start_byte_offset=volume_start_byte_offset,
            fat_start_byte_offset=volume_start_byte_offset,
            data_start_byte_offset=volume_start_byte_offset,
            cluster_size_bytes=(
                boot_sector.bytes_per_sector * boot_sector.sectors_per_cluster
            ),
            data_cluster_count=65_540,
        )

    monkeypatch.setattr(
        geometry_module,
        "calculate_fat32_layout",
        return_mismatched_layout,
    )

    with pytest.raises(ValueError, match="does not match the requested count"):
        calculate_fat32_image_geometry()


def test_default_geometry_recalculates_to_the_same_fat32_layout():
    geometry = calculate_fat32_image_geometry()

    assert calculate_fat32_layout(
        boot_sector=geometry.boot_sector,
        volume_start_byte_offset=geometry.layout.volume_start_byte_offset,
    ) == geometry.layout


def test_default_partition_entry_round_trips_through_mbr_parser():
    geometry = calculate_fat32_image_geometry()

    assert parse_mbr_partition_table(
        _serialize_mbr_entry(geometry.partition_entry)
    ) == (geometry.partition_entry,)


def test_default_boot_sector_fields_round_trip_through_boot_parser():
    geometry = calculate_fat32_image_geometry()

    assert parse_fat32_boot_sector(
        _serialize_fat32_boot_sector(geometry.boot_sector)
    ) == geometry.boot_sector


def test_default_partition_range_matches_volume_start_and_disk_end():
    geometry = calculate_fat32_image_geometry()

    assert get_partition_byte_range(
        entry=geometry.partition_entry,
        disk_size=geometry.disk_size_bytes,
        logical_sector_size=geometry.logical_sector_size,
    ) == (
        geometry.layout.volume_start_byte_offset,
        geometry.disk_size_bytes,
    )


def test_calculate_fat32_image_geometry_requires_keyword_arguments():
    with pytest.raises(TypeError):
        calculate_fat32_image_geometry(65_541)
