from dataclasses import dataclass
from .boot_sector import Fat32BootSector


@dataclass(frozen=True, slots=True)
class Fat32Layout:
    volume_start_byte_offset: int
    fat_start_byte_offset: int
    data_start_byte_offset: int
    cluster_size_bytes: int
    data_cluster_count: int

def calculate_fat32_layout(
    boot_sector: Fat32BootSector,
    volume_start_byte_offset: int,
) -> Fat32Layout:
    """
    Calculate the byte offsets and cluster geometry of a FAT32 volume.

    :param boot_sector: Parsed and validated FAT32 boot-sector information.
    :param volume_start_byte_offset: Absolute byte offset where the volume begins.
    :return: Calculated FAT32 volume layout.
    :raises ValueError: If the volume offset or calculated layout is invalid.
    """
    if volume_start_byte_offset < 0:
        raise ValueError("Volume start byte offset must not be negative.")
    cluster_size_bytes = boot_sector.bytes_per_sector * boot_sector.sectors_per_cluster
    fat_sector = boot_sector.reserved_sector_count + boot_sector.active_fat * boot_sector.sectors_per_fat
    fat_start_byte_offset = volume_start_byte_offset + fat_sector * boot_sector.bytes_per_sector
    fat_region_sector_count = boot_sector.fat_count * boot_sector.sectors_per_fat
    first_data_sector = boot_sector.reserved_sector_count + fat_region_sector_count
    if first_data_sector >= boot_sector.total_sectors:
        raise ValueError("FAT32 regions exceed the total sector count.")
    data_start_byte_offset = volume_start_byte_offset + first_data_sector * boot_sector.bytes_per_sector
    data_sector_count = boot_sector.total_sectors - first_data_sector
    data_cluster_count = data_sector_count // boot_sector.sectors_per_cluster
    if data_cluster_count < 65_525:
        raise ValueError("Volume does not contain enough data clusters for FAT32.")
    if data_cluster_count > 0x0FFFFFF5:
        raise ValueError("FAT32 data cluster count exceeds the supported maximum.")
    fat_entry_capacity = boot_sector.sectors_per_fat * boot_sector.bytes_per_sector // 4
    required_fat_entries = data_cluster_count + 2
    if required_fat_entries > fat_entry_capacity:
        raise ValueError("FAT32 table is too small for the data cluster count.")
    maximum_cluster_number = data_cluster_count + 1
    if boot_sector.root_directory_cluster > maximum_cluster_number:
        raise ValueError("FAT32 root directory cluster is outside the data region.")
    return Fat32Layout(
        volume_start_byte_offset=volume_start_byte_offset,
        fat_start_byte_offset=fat_start_byte_offset,
        data_start_byte_offset=data_start_byte_offset,
        cluster_size_bytes=cluster_size_bytes,
        data_cluster_count=data_cluster_count,
    )


def cluster_to_byte_offset(
    layout: Fat32Layout,
    cluster_number: int,
) -> int:
    """
    Convert a FAT32 data cluster number to its absolute byte offset.

    :param layout: Calculated FAT32 volume layout.
    :param cluster_number: FAT32 data cluster number to locate.
    :return: Absolute byte offset of the cluster in the disk image.
    :raises ValueError: If the cluster number is outside the data region.
    """
    if cluster_number < 2:
        raise ValueError("FAT32 cluster number must be at least 2.")
    maximum_cluster_number = layout.data_cluster_count + 1
    if cluster_number > maximum_cluster_number:
        raise ValueError("FAT32 cluster number exceeds the data region.")
    cluster_index = cluster_number - 2
    return layout.data_start_byte_offset + cluster_index * layout.cluster_size_bytes