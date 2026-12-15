from dataclasses import dataclass
from ..partition.mbr import (
    MbrPartitionEntry, 
    get_partition_byte_range, 
    FAT32_PARTITION_TYPES,
)
@dataclass(frozen=True, slots=True)
class Fat32BootSector:
    bytes_per_sector: int
    sectors_per_cluster: int
    reserved_sector_count: int
    fat_count: int
    total_sectors: int
    sectors_per_fat: int
    root_directory_cluster: int
    active_fat: int = 0

def parse_fat32_boot_sector(data: bytes) -> Fat32BootSector:
    """
    Parse the essential fields of a FAT32 boot sector.

    :param data: Bytes beginning at the start of a FAT32 volume.
    :return: Parsed and validated FAT32 boot-sector information.
    :raises EOFError: If fewer than 512 bytes are available.
    :raises ValueError: If a required FAT32 field is invalid.
    """
    if len(data) < 512:
        raise EOFError("FAT32 boot sector must contain at least 512 bytes.")
    if data[510:512] != b"\x55\xAA":
        raise ValueError("FAT boot signature must be 0x55AA.")
    bytes_per_sector = int.from_bytes(data[11:13], byteorder="little")
    sectors_per_cluster = data[13]
    reserved_sector_count = int.from_bytes(data[14:16], byteorder="little")
    fat_count = data[16]
    root_entry_count = int.from_bytes(data[17:19], byteorder="little")
    total_sectors_16 = int.from_bytes(data[19:21], byteorder="little")
    sectors_per_fat_16 = int.from_bytes(data[22:24], byteorder="little")
    total_sectors = int.from_bytes(data[32:36], byteorder="little")
    sectors_per_fat = int.from_bytes(data[36:40], byteorder="little")
    flags = int.from_bytes(data[40:42], byteorder="little")
    active_fat = flags & 0x0F if flags & 0x80 else 0
    file_system_version = int.from_bytes(data[42:44], byteorder="little")
    root_directory_cluster = int.from_bytes(data[44:48], byteorder="little")

    if bytes_per_sector not in (512, 1024, 2048, 4096):
        raise ValueError("Invalid bytes per sector.")
    if sectors_per_cluster not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("Invalid sectors per cluster.")
    if reserved_sector_count <= 0:
        raise ValueError("Reserved sector count must be positive.")
    if fat_count not in (1, 2):
        raise ValueError("FAT count must be 1 or 2.")
    if active_fat >= fat_count:
        raise ValueError("Active FAT index exceeds the FAT count.")
    if root_entry_count != 0:
        raise ValueError("FAT32 root entry count must be zero.")
    if total_sectors_16 != 0:
        raise ValueError("FAT32 total sector count must use the 32-bit field.")
    if sectors_per_fat_16 != 0:
        raise ValueError("FAT32 16-bit FAT size must be zero.")
    if total_sectors <= 0:
        raise ValueError("FAT32 total sector count must be positive.")
    if sectors_per_fat <= 0:
        raise ValueError("FAT32 sectors per FAT must be positive.")
    if file_system_version != 0:
        raise ValueError("Unsupported FAT32 file system version.")
    if root_directory_cluster < 2:
        raise ValueError("FAT32 root directory cluster must be at least 2.")
    
    return Fat32BootSector(
        bytes_per_sector=bytes_per_sector,
        sectors_per_cluster=sectors_per_cluster,
        reserved_sector_count=reserved_sector_count,
        fat_count=fat_count,
        total_sectors=total_sectors,
        sectors_per_fat=sectors_per_fat,
        root_directory_cluster=root_directory_cluster,
        active_fat=active_fat,
    )

def read_fat32_partition_boot_sector(
    disk_data: bytes,
    entry: MbrPartitionEntry,
    logical_sector_size: int = 512,
) -> Fat32BootSector:
    """
    Read, parse, and validate the boot sector of an MBR FAT32 partition..

    :param disk_data: Complete disk image bytes beginning at LBA 0.
    :param entry: MBR partition entry identifying the FAT32 volume.
    :param logical_sector_size: Number of bytes in one disk logical sector.
    :return: Parsed and validated FAT32 boot-sector information.
    :raises ValueError: If the partition type, boot sector, or declared volume size is invalid.
    :raises EOFError: If the partition or boot sector exceeds available data.
    """
    if entry.partition_type not in FAT32_PARTITION_TYPES:
        raise ValueError("Partition type is not supported as FAT32.")
    partition_start, partition_end = get_partition_byte_range(
        entry=entry,
        disk_size=len(disk_data),
        logical_sector_size=logical_sector_size,
    )
    boot_sector_end = partition_start + 512
    if boot_sector_end > partition_end:
        raise EOFError("FAT32 boot sector exceeds the partition boundary.")
    boot_sector = parse_fat32_boot_sector(disk_data[partition_start:boot_sector_end])
    partition_size = partition_end - partition_start
    volume_size = boot_sector.total_sectors * boot_sector.bytes_per_sector
    if volume_size > partition_size:
        raise ValueError("FAT32 volume exceeds the MBR partition size.")
    return boot_sector