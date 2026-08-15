from .layout import Fat32Layout
from enum import Enum

FAT32_FREE_CLUSTER = 0x00000000
FAT32_RESERVED_MIN = 0x0FFFFFF0
FAT32_RESERVED_MAX = 0x0FFFFFF6
FAT32_BAD_CLUSTER = 0x0FFFFFF7
FAT32_END_OF_CHAIN_MIN = 0x0FFFFFF8

class Fat32EntryKind(Enum):
    FREE = "free"
    NEXT_CLUSTER = "next_cluster"
    RESERVED = "reserved"
    BAD_CLUSTER = "bad_cluster"
    END_OF_CHAIN = "end_of_chain"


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

def classify_fat32_entry(entry_value: int) -> Fat32EntryKind:
    """
    Classify a masked 28-bit FAT32 entry value.

    :param entry_value: FAT32 entry value after removing its reserved high bits.
    :return: Meaning of the FAT32 entry value.
    :raises ValueError: If the value is outside the 28-bit FAT32 range.
    """
    if entry_value < 0 or entry_value > 0x0FFFFFFF:
        raise ValueError("FAT32 entry value must fit within 28 bits.")
    if entry_value == FAT32_FREE_CLUSTER:
        return Fat32EntryKind.FREE
    if entry_value == 1 or FAT32_RESERVED_MIN <= entry_value <= FAT32_RESERVED_MAX:
        return Fat32EntryKind.RESERVED
    if entry_value == FAT32_BAD_CLUSTER:
        return Fat32EntryKind.BAD_CLUSTER
    if entry_value >= FAT32_END_OF_CHAIN_MIN:
        return Fat32EntryKind.END_OF_CHAIN
    return Fat32EntryKind.NEXT_CLUSTER

def read_fat32_cluster_chain(
    disk_data: bytes,
    layout: Fat32Layout,
    first_cluster: int,
) -> tuple[int, ...]:
    """
    Follow a FAT32 cluster chain beginning at the given cluster.

    :param disk_data: Complete disk image bytes.
    :param layout: Calculated FAT32 volume layout.
    :param first_cluster: First data cluster in the file or directory.
    :return: Ordered cluster numbers in the complete chain.
    :raises ValueError: If the chain is invalid, damaged, or cyclic.
    :raises EOFError: If a required FAT entry is unavailable.
    """
    chain: list[int] = []
    visited: set[int] = set()
    current_cluster = first_cluster
    maximum_cluster_number = layout.data_cluster_count + 1
    while True:
        if current_cluster in visited:
            raise ValueError("FAT32 cluster chain contains a cycle.")
        entry_value = read_fat32_entry(
            disk_data=disk_data,
            layout=layout,
            cluster_number=current_cluster,
        )
        visited.add(current_cluster)
        chain.append(current_cluster)
        entry_kind = classify_fat32_entry(entry_value)
        if entry_kind is Fat32EntryKind.END_OF_CHAIN:
            return tuple(chain)
        if entry_kind is Fat32EntryKind.FREE:
            raise ValueError("FAT32 cluster chain reaches a free cluster.")
        if entry_kind is Fat32EntryKind.RESERVED:
            raise ValueError("FAT32 cluster chain reaches a reserved entry.")
        if entry_kind is Fat32EntryKind.BAD_CLUSTER:
            raise ValueError("FAT32 cluster chain reaches a bad cluster.")
        if not 2 <= entry_value <= maximum_cluster_number:
            raise ValueError("FAT32 cluster chain points outside the data region.")
        current_cluster = entry_value
        