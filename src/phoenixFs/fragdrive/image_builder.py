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