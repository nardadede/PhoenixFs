from dataclasses import dataclass
from collections.abc import Iterator
from .clusters import read_cluster
from .fat import FAT32_RESERVED_MIN, read_fat32_cluster_chain
from .layout import Fat32Layout
from enum import Enum

FAT32_DIRECTORY_ENTRY_SIZE = 32
FAT32_END_OF_DIRECTORY_MARKER = 0x00
FAT32_DELETED_ENTRY_MARKER = 0xE5
FAT32_LONG_FILE_NAME_ATTRIBUTE = 0x0F
FAT32_LONG_FILE_NAME_ATTRIBUTE_MASK = 0x3F
FAT32_MAX_DIRECTORY_SIZE = 65_536 * FAT32_DIRECTORY_ENTRY_SIZE
FAT32_VOLUME_ID_ATTRIBUTE = 0x08
FAT32_DIRECTORY_ATTRIBUTE = 0x10
FAT32_ENTRY_TYPE_MASK = 0x18

class Fat32DirectoryEntryKind(Enum):
    REGULAR_FILE = "regular_file"
    DIRECTORY = "directory"
    VOLUME_LABEL = "volume_label"

@dataclass(frozen=True, slots=True)
class Fat32DirectoryEntry:
    raw_short_name: bytes
    attributes: int
    first_cluster: int
    file_size: int
    deleted: bool

def classify_fat32_directory_entry(
    entry: Fat32DirectoryEntry,
) -> Fat32DirectoryEntryKind:
    """
    Classify a parsed FAT32 short directory entry.

    :param entry: Parsed FAT32 short directory entry.
    :return: The type represented by the entry attributes.
    :raises ValueError: If the attributes represent an invalid entry type.
    """
    if (
        entry.attributes & FAT32_LONG_FILE_NAME_ATTRIBUTE_MASK
    ) == FAT32_LONG_FILE_NAME_ATTRIBUTE:
        raise ValueError(
            "Long file name attributes cannot be classified as a short "
            "directory entry."
        )

    entry_type = entry.attributes & FAT32_ENTRY_TYPE_MASK
    if entry_type == 0:
        return Fat32DirectoryEntryKind.REGULAR_FILE
    if entry_type == FAT32_DIRECTORY_ATTRIBUTE:
        return Fat32DirectoryEntryKind.DIRECTORY
    if entry_type == FAT32_VOLUME_ID_ATTRIBUTE:
        return Fat32DirectoryEntryKind.VOLUME_LABEL
    raise ValueError(
        "FAT32 directory entry cannot be both a directory and a volume label."
    )

def parse_fat32_short_directory_entry(
    entry_data: bytes,
) -> Fat32DirectoryEntry:
    """
    Parse one FAT32 short-name directory entry.

    :param entry_data: Bytes beginning with one 32-byte directory entry.
    :return: Parsed FAT32 short directory-entry information.
    :raises EOFError: If the complete 32-byte entry is unavailable.
    :raises ValueError: If the record is not a parseable short directory entry.
    """
    if len(entry_data) < FAT32_DIRECTORY_ENTRY_SIZE:
        raise EOFError("FAT32 directory entry is incomplete.")
    if entry_data[0] == FAT32_END_OF_DIRECTORY_MARKER:
        raise ValueError("End-of-directory marker is not a short directory entry.")
    attributes = entry_data[11]
    if (attributes & FAT32_LONG_FILE_NAME_ATTRIBUTE_MASK) == FAT32_LONG_FILE_NAME_ATTRIBUTE:
        raise ValueError("Long file name record is not a short directory entry.")
    raw_short_name = entry_data[0:11]
    deleted = entry_data[0] == FAT32_DELETED_ENTRY_MARKER
    cluster_high = int.from_bytes(entry_data[20:22], byteorder="little")
    cluster_low = int.from_bytes(entry_data[26:28], byteorder="little")
    first_cluster = (cluster_high << 16) | cluster_low
    if first_cluster == 1 or first_cluster >= FAT32_RESERVED_MIN:
        raise ValueError("FAT32 directory entry contains an invalid first cluster.")
    file_size = int.from_bytes(entry_data[28:32], byteorder="little")
    return Fat32DirectoryEntry(
        raw_short_name=raw_short_name,
        attributes=attributes,
        first_cluster=first_cluster,
        file_size=file_size,
        deleted=deleted,
    )


def read_fat32_directory_data(
    disk_data: bytes,
    layout: Fat32Layout,
    first_cluster: int,
) -> bytes:
    """Read the complete contents of a FAT32 directory cluster chain.

    :param disk_data: Complete disk image bytes.
    :param layout: Calculated FAT32 volume layout.
    :param first_cluster: First cluster of the directory.
    :return: Complete directory bytes in FAT chain order.
    :raises ValueError: If the directory cluster chain or size is invalid.
    :raises EOFError: If a FAT entry or directory cluster is incomplete.
    """
    cluster_chain = read_fat32_cluster_chain(
        disk_data=disk_data,
        layout=layout,
        first_cluster=first_cluster,
    )
    directory_data_size = len(cluster_chain) * layout.cluster_size_bytes
    if directory_data_size > FAT32_MAX_DIRECTORY_SIZE:
        raise ValueError("FAT32 directory exceeds the maximum supported size.")
    parts: list[bytes] = []
    for cluster_number in cluster_chain:
        cluster_data = read_cluster(
            disk_data=disk_data,
            layout=layout,
            cluster_number=cluster_number,
        )
        parts.append(cluster_data)
    return b"".join(parts)

def iter_fat32_short_directory_entries(
    directory_data: bytes,
) -> Iterator[Fat32DirectoryEntry]:
    """
    Iterate over short-name entries in FAT32 directory data.

    :param directory_data: Complete bytes of a FAT32 directory cluster chain.
    :yield: Active short entries and deleted short-entry candidates.
    :raises EOFError: If the data ends with an incomplete directory entry.
    :raises ValueError: If a short directory entry contains invalid fields.
    """
    if len(directory_data) % FAT32_DIRECTORY_ENTRY_SIZE != 0:
        raise EOFError("FAT32 directory data ends with an incomplete entry.")
    for entry_offset in range(0, len(directory_data), FAT32_DIRECTORY_ENTRY_SIZE):
        entry_data = directory_data[entry_offset: entry_offset + FAT32_DIRECTORY_ENTRY_SIZE]
        if entry_data[0] == FAT32_END_OF_DIRECTORY_MARKER:
            return
        attributes = entry_data[11]
        if (attributes & FAT32_LONG_FILE_NAME_ATTRIBUTE_MASK) == FAT32_LONG_FILE_NAME_ATTRIBUTE:
            continue
        yield parse_fat32_short_directory_entry(
            entry_data=entry_data,
        )