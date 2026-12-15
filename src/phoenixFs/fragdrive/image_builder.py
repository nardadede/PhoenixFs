from ..partition.mbr import FAT32_PARTITION_TYPES
from .geometry import Fat32ImageGeometry

def build_mbr_sector(
    geometry: Fat32ImageGeometry,
) -> bytes:
    """
    Build the first logical sector of an MBR disk image.

    :param geometry: Calculated FAT32 disk-image geometry.
    :return: Complete MBR logical-sector bytes.
    :raises ValueError: If the geometry or partition entry cannot be serialized.
    """
    if geometry.logical_sector_size not in (512, 4096):
        raise ValueError("Logical sector size must be 512 or 4096 bytes.")
    entry = geometry.partition_entry
    if not 0 <= entry.entry_index < 4:
        raise ValueError("MBR partition entry index must be between 0 and 3.")
    if entry.partition_type not in FAT32_PARTITION_TYPES:
        raise ValueError("Partition type is not supported as FAT32.")
    if entry.start_lba <= 0:
        raise ValueError("Partition start LBA must be positive.")
    if entry.start_lba > 0xFFFFFFFF:
        raise ValueError("Partition start LBA exceeds the MBR field size.")
    if entry.sector_count <= 0:
        raise ValueError("Partition sector count must be positive.")
    if entry.sector_count > 0xFFFFFFFF:
        raise ValueError("Partition sector count exceeds the MBR field size.")
    partition_end_lba = entry.start_lba + entry.sector_count
    if partition_end_lba > 0x1_0000_0000:
        raise ValueError("Partition end LBA exceeds the MBR address space.")
    partition_end_byte_offset = partition_end_lba * geometry.logical_sector_size
    if partition_end_byte_offset > geometry.disk_size_bytes:
        raise ValueError("MBR partition exceeds the generated disk size.")
    mbr_sector = bytearray(geometry.logical_sector_size)
    entry_offset = 446 + entry.entry_index * 16
    mbr_sector[entry_offset] = 0x80 if entry.bootable else 0x00
    mbr_sector[entry_offset + 4] = entry.partition_type
    mbr_sector[entry_offset + 8 : entry_offset + 12] = entry.start_lba.to_bytes(4, byteorder="little")
    mbr_sector[entry_offset + 12 : entry_offset + 16] = entry.sector_count.to_bytes(4, byteorder="little")
    mbr_sector[510:512] = b"\x55\xAA"
    return bytes(mbr_sector)

def build_fat32_boot_sector(
    geometry: Fat32ImageGeometry,
) -> bytes:
    """
    Build the FAT32 volume boot sector described by the image geometry.

    :param geometry: Calculated FAT32 disk-image geometry.
    :return: Complete FAT32 boot-sector bytes.
    :raises ValueError: If the geometry cannot be serialized as a FAT32 boot sector.
    """
    boot = geometry.boot_sector
    entry = geometry.partition_entry
    if boot.bytes_per_sector not in (512, 1024, 2048, 4096):
        raise ValueError("Invalid bytes per sector.")
    if boot.sectors_per_cluster not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("Invalid sectors per cluster.")
    cluster_size_bytes = boot.bytes_per_sector * boot.sectors_per_cluster
    if cluster_size_bytes > 32_768:
        raise ValueError("FAT32 cluster size must not exceed 32768 bytes.")
    if boot.reserved_sector_count < 7:
        raise ValueError("FAT32 reserved sector count must be at least 7.")
    if boot.reserved_sector_count > 0xFFFF:
        raise ValueError("FAT32 reserved sector count exceeds the 16-bit field size.")
    if boot.fat_count not in (1, 2):
        raise ValueError("FAT count must be 1 or 2.")
    if boot.total_sectors <= 0:
        raise ValueError("FAT32 total sector count must be positive.")
    if boot.total_sectors > 0xFFFFFFFF:
        raise ValueError("FAT32 total sector count exceeds the 32-bit field size.")
    if boot.sectors_per_fat <= 0:
        raise ValueError("FAT32 sectors per FAT must be positive.")
    if boot.sectors_per_fat > 0xFFFFFFFF:
        raise ValueError("FAT32 sectors per FAT exceeds the 32-bit field size.")
    if boot.root_directory_cluster < 2:
        raise ValueError("FAT32 root directory cluster must be at least 2.")
    if boot.root_directory_cluster > 0x0FFFFFEF:
        raise ValueError("FAT32 root directory cluster exceeds the supported maximum.")
    if entry.start_lba <= 0:
        raise ValueError("Partition start LBA must be positive.")
    if entry.start_lba > 0xFFFFFFFF:
        raise ValueError("FAT32 hidden sector count exceeds the 32-bit field size.")
    volume_size_bytes = boot.total_sectors * boot.bytes_per_sector
    if volume_size_bytes > geometry.partition_size_bytes:
        raise ValueError("FAT32 volume exceeds the generated partition size.")
    boot_sector = bytearray(boot.bytes_per_sector)
    boot_sector[0:3] = b"\xEB\x58\x90"
    boot_sector[3:11] = b"PHOENIX "
    boot_sector[11:13] = boot.bytes_per_sector.to_bytes(
        2,
        byteorder="little",
    )
    boot_sector[13] = boot.sectors_per_cluster
    boot_sector[14:16] = boot.reserved_sector_count.to_bytes(
        2,
        byteorder="little",
    )
    boot_sector[16] = boot.fat_count
    boot_sector[21] = 0xF8
    boot_sector[24:26] = (63).to_bytes(2, byteorder="little")
    boot_sector[26:28] = (255).to_bytes(2, byteorder="little")
    boot_sector[28:32] = entry.start_lba.to_bytes(4, byteorder="little")
    boot_sector[32:36] = boot.total_sectors.to_bytes(4, byteorder="little")
    boot_sector[36:40] = boot.sectors_per_fat.to_bytes(
        4,
        byteorder="little",
    )
    boot_sector[44:48] = boot.root_directory_cluster.to_bytes(
        4,
        byteorder="little",
    )
    boot_sector[48:50] = (1).to_bytes(2, byteorder="little")
    boot_sector[50:52] = (6).to_bytes(2, byteorder="little")
    boot_sector[64] = 0x80
    boot_sector[66] = 0x29
    boot_sector[67:71] = (0x53464850).to_bytes(4, byteorder="little")
    boot_sector[71:82] = b"PHOENIXFS  "
    boot_sector[82:90] = b"FAT32   "
    boot_sector[510:512] = b"\x55\xAA"
    return bytes(boot_sector)

def build_fat32_fsinfo_sector(
    geometry: Fat32ImageGeometry,
) -> bytes:
    """
    Build the FAT32 FSInfo sector for the generated volume.

    :param geometry: Calculated FAT32 disk-image geometry.
    :return: Complete FAT32 FSInfo-sector bytes.
    :raises ValueError: If the geometry cannot contain a valid FSInfo sector.
    """
    if geometry.boot_sector.bytes_per_sector not in (512, 1024, 2048, 4096):
        raise ValueError("Invalid bytes per sector.")
    if geometry.boot_sector.reserved_sector_count <= 1:
        raise ValueError("FAT32 reserved sector count must include sector 1 for FSInfo.")
    boot = geometry.boot_sector
    empty_sector = bytearray(boot.bytes_per_sector)
    empty_sector[0:4] = (0x41615252).to_bytes(4, byteorder="little")
    empty_sector[484:488] = (0x61417272).to_bytes(
        4,
        byteorder="little",
    )
    empty_sector[488:492] = (0xFFFFFFFF).to_bytes(
        4,
        byteorder="little",
    )
    empty_sector[492:496] = (0xFFFFFFFF).to_bytes(
        4,
        byteorder="little",
    )
    empty_sector[508:512] = (0xAA550000).to_bytes(
        4,
        byteorder="little",
    )
    return bytes(empty_sector)

def build_initial_fat32_table(
    geometry: Fat32ImageGeometry,
) -> bytes:
    """
    Build one initial FAT32 table for an empty generated volume.

    :param geometry: Calculated FAT32 disk-image geometry.
    :return: One complete FAT32 table with the root directory allocated.
    :raises ValueError: If the geometry cannot be represented by the FAT table.
    """
    boot = geometry.boot_sector
    layout = geometry.layout
    if boot.bytes_per_sector not in (512, 1024, 2048, 4096):
        raise ValueError("Invalid bytes per sector.")
    if boot.sectors_per_fat <= 0:
        raise ValueError("FAT32 sectors per FAT must be positive.")
    if layout.data_cluster_count <= 0:
        raise ValueError("FAT32 data cluster count must be positive.")
    fat_size_bytes = boot.sectors_per_fat * boot.bytes_per_sector
    entry_capacity = fat_size_bytes // 4
    required_entries = layout.data_cluster_count + 2
    if entry_capacity < required_entries:
        raise ValueError("FAT32 table is too small for the data cluster count.")
    if boot.root_directory_cluster < 2:
        raise ValueError("FAT32 root directory cluster must be at least 2.")
    if boot.root_directory_cluster > layout.data_cluster_count + 1:
        raise ValueError("FAT32 root directory cluster is outside the data region.")
    fat_table = bytearray(fat_size_bytes)
    fat_table[0:4] = (0x0FFFFFF8).to_bytes(
        4,
        byteorder="little",
    )
    fat_table[4:8] = (0x0FFFFFFF).to_bytes(
        4,
        byteorder="little",
    )
    root_entry_offset = boot.root_directory_cluster * 4
    fat_table[root_entry_offset : root_entry_offset + 4]     = (0x0FFFFFFF).to_bytes(
        4,
        byteorder="little",
    )
    return bytes(fat_table)

def build_empty_fat32_image(geometry: Fat32ImageGeometry) -> bytes:
    """Assemble a blank MBR disk using geometry from calculate_fat32_image_geometry."""
    mbr = build_mbr_sector(geometry)
    boot = build_fat32_boot_sector(geometry)
    fsinfo = build_fat32_fsinfo_sector(geometry)
    fat = build_initial_fat32_table(geometry)
    disk = bytearray(geometry.disk_size_bytes)
    disk[:len(mbr)] = mbr
    volume_start = geometry.layout.volume_start_byte_offset
    for sector in (0, 6):
        start = volume_start + sector * len(boot)
        disk[start:start + len(boot)] = boot
        disk[start + len(boot):start + 2 * len(boot)] = fsinfo
    for index in range(geometry.boot_sector.fat_count):
        start = geometry.layout.fat_start_byte_offset + index * len(fat)
        disk[start:start + len(fat)] = fat
    return bytes(disk)
