from dataclasses import dataclass

from ..fat32.boot_sector import Fat32BootSector
from ..fat32.layout import (
    Fat32Layout,
    calculate_fat32_layout,
)
from ..partition.mbr import MbrPartitionEntry


@dataclass(frozen=True, slots=True)
class Fat32ImageGeometry:
    """Store the calculated geometry of a generated FAT32 disk image."""
    logical_sector_size: int
    partition_entry: MbrPartitionEntry
    boot_sector: Fat32BootSector
    layout: Fat32Layout
    volume_size_bytes: int
    partition_size_bytes: int
    disk_size_bytes: int


def calculate_fat32_image_geometry(
    *,
    data_cluster_count: int = 65_541,
    bytes_per_sector: int = 512,
    sectors_per_cluster: int = 8,
    logical_sector_size: int = 512,
    partition_start_lba: int = 2_048,
) -> Fat32ImageGeometry:
    """
    Calculate the geometry of a generated MBR/FAT32 disk image.

    :param data_cluster_count: Number of clusters in the FAT32 data region.
    :param bytes_per_sector: Number of bytes in one FAT32 sector.
    :param sectors_per_cluster: Number of sectors in one data cluster.
    :param logical_sector_size: Number of bytes represented by one MBR LBA.
    :param partition_start_lba: LBA where the FAT32 partition begins.
    :return: All calculated partition, boot-sector, layout, and size information.
    :raises ValueError: If an input or calculated on-disk field is invalid.
    """
    if data_cluster_count < 65_525:
        raise ValueError("FAT32 data cluster count is below the supported minimum.")
    if data_cluster_count > 0x0FFFFFEE:
        raise ValueError("FAT32 data cluster count exceeds the supported maximum.")
    if bytes_per_sector not in (512, 1024, 2048, 4096):
        raise ValueError("Invalid bytes per sector.")
    if sectors_per_cluster not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("Invalid sectors per cluster.")
    if logical_sector_size not in (512, 4096):
        raise ValueError("Logical sector size must be 512 or 4096 bytes.")
    if partition_start_lba <= 0:
        raise ValueError("Partition start LBA must be positive.")
    if partition_start_lba > 0xFFFFFFFF:
        raise ValueError("Partition start LBA exceeds the MBR field size.")
    cluster_size_bytes = bytes_per_sector * sectors_per_cluster
    if cluster_size_bytes > 32_768:
        raise ValueError("FAT32 cluster size must not exceed 32768 bytes.")

    reserved_sector_count = 32
    fat_count = 2
    root_directory_cluster = 2

    fat_entry_count = data_cluster_count + 2
    fat_size_bytes = fat_entry_count * 4
    sectors_per_fat = (fat_size_bytes + bytes_per_sector - 1) // bytes_per_sector
    if sectors_per_fat > 0xFFFFFFFF:
        raise ValueError("FAT32 sectors per FAT exceeds the 32-bit field size.")
    first_data_sector = reserved_sector_count + fat_count * sectors_per_fat
    data_sector_count = data_cluster_count * sectors_per_cluster
    total_sectors = first_data_sector + data_sector_count
    if total_sectors > 0xFFFFFFFF:
        raise ValueError("FAT32 total sector count exceeds the 32-bit field size.")
    volume_size_bytes = total_sectors * bytes_per_sector
    partition_sector_count = (volume_size_bytes + logical_sector_size - 1) // logical_sector_size
    if partition_sector_count > 0xFFFFFFFF:
        raise ValueError("Partition sector count exceeds the MBR field size.")
    partition_end_lba = partition_start_lba + partition_sector_count
    if partition_end_lba > 0x1_0000_0000:
        raise ValueError("Partition end LBA exceeds the MBR address space.")
    volume_start_byte_offset = partition_start_lba * logical_sector_size
    partition_size_bytes = partition_sector_count * logical_sector_size
    disk_size_bytes = volume_start_byte_offset + partition_size_bytes
    partition_entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=partition_start_lba,
        sector_count=partition_sector_count,
    )
    boot_sector = Fat32BootSector(
        bytes_per_sector=bytes_per_sector,
        sectors_per_cluster=sectors_per_cluster,
        reserved_sector_count=reserved_sector_count,
        fat_count=fat_count,
        total_sectors=total_sectors,
        sectors_per_fat=sectors_per_fat,
        root_directory_cluster=root_directory_cluster,
    )
    layout = calculate_fat32_layout(
        boot_sector=boot_sector,
        volume_start_byte_offset=volume_start_byte_offset,
    )
    if layout.data_cluster_count != data_cluster_count:
        raise ValueError(
            "Calculated FAT32 data cluster count does not match "
            "the requested count."
        )
    return Fat32ImageGeometry(
        logical_sector_size=logical_sector_size,
        partition_entry=partition_entry,
        boot_sector=boot_sector,
        layout=layout,
        volume_size_bytes=volume_size_bytes,
        partition_size_bytes=partition_size_bytes,
        disk_size_bytes=disk_size_bytes,
    )
