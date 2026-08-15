from .directory import (
    Fat32DirectoryEntry, 
    FAT32_DIRECTORY_ATTRIBUTE, 
    FAT32_VOLUME_ID_ATTRIBUTE, 
    iter_fat32_short_directory_entries,
)


def is_deleted_jpeg_entry(
    entry: Fat32DirectoryEntry,
) -> bool:
    """
    Return whether a directory entry is a deleted non-empty JPEG candidate.

    :param entry: Parsed FAT32 short directory entry.
    :return: True if the entry metadata identifies a deleted JPG candidate."""
    if not entry.deleted:
        return False
    if entry.attributes & FAT32_DIRECTORY_ATTRIBUTE:
        return False
    if entry.attributes & FAT32_VOLUME_ID_ATTRIBUTE:
        return False
    if entry.file_size <= 0:
        return False
    if entry.first_cluster < 2:
        return False
    return entry.raw_short_name[8:11].upper() == b"JPG"

def find_deleted_jpeg_entries(
    directory_data: bytes,
) -> tuple[Fat32DirectoryEntry, ...]:
    """
    Find deleted JPEG candidates in FAT32 directory data.

    :param directory_data: Complete bytes of a FAT32 directory.
    :return: Deleted JPEG directory entries in their original order.
    :raises EOFError: If directory data contains an incomplete entry.
    :raises ValueError: If a short directory entry is invalid.
    """
    matches: list[Fat32DirectoryEntry] = []
    entries = iter_fat32_short_directory_entries(
        directory_data=directory_data,
    )
    for entry in entries:
        if is_deleted_jpeg_entry(entry):
            matches.append(entry)
    return tuple(matches)