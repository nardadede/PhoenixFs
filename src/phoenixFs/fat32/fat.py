from .layout import Fat32Layout

def read_fat32_entry(
    disk_data: bytes,
    layout: Fat32Layout,
    cluster_number: int,
) -> int:
    """
    Read the FAT32 table entry associated with a data cluster.

    :param disk_data: Complete disk image bytes.
    :param layout: Calculated FAT32 volume layout.
    :param cluster_number: Data cluster whose FAT entry will be read.
    :return: FAT32 entry value with its reserved high four bits removed.
    :raises ValueError: If the cluster number is outside the data region.
    :raises EOFError: If the complete FAT entry is not available.
    """
    if cluster_number < 2:
        raise ValueError("FAT32 cluster number must be at least 2.")
    maximum_cluster_number = layout.data_cluster_count + 1
    if cluster_number > maximum_cluster_number:
        raise ValueError("FAT32 cluster number exceeds the data region.")
    entry_offset = layout.fat_start_byte_offset + cluster_number * 4
    entry_end = entry_offset + 4
    if entry_end > len(disk_data):
        raise EOFError("FAT32 entry exceeds the disk image size.")
    entry_value = int.from_bytes(disk_data[entry_offset:entry_end], byteorder="little")
    return entry_value & 0x0FFFFFFF