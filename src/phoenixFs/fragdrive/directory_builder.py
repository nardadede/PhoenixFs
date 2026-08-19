from ..fat32.directory import (
    FAT32_DIRECTORY_ENTRY_SIZE,
    parse_fat32_short_directory_entry,
)
from .geometry import Fat32ImageGeometry


FAT32_ARCHIVE_ATTRIBUTE = 0x20
FAT32_DIRECTORY_ATTRIBUTE = 0x10
FAT32_VOLUME_ID_ATTRIBUTE = 0x08
FAT32_LONG_FILE_NAME_ATTRIBUTE = 0x0F
FAT32_LONG_FILE_NAME_ATTRIBUTE_MASK = 0x3F
FAT32_RESERVED_ATTRIBUTE_MASK = 0xC0
FAT32_EPOCH_DATE = 0x0021
FAT32_SUPPORTED_SHORT_NAME_CHARACTERS = frozenset(
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789$%'-_@~`!(){}^#&"
)


def build_fat32_short_file_entry(
    geometry: Fat32ImageGeometry,
    raw_short_name: bytes,
    first_cluster: int,
    file_size: int,
    attributes: int = FAT32_ARCHIVE_ATTRIBUTE,
) -> bytes:
    """
    Build one active FAT32 8.3 short-name regular-file entry.

    :param geometry: Calculated FAT32 disk-image geometry.
    :param raw_short_name: Exact 11-byte padded 8.3 short name.
    :param first_cluster: First data cluster allocated to the file.
    :param file_size: File size in bytes.
    :param attributes: One-byte regular-file FAT32 attributes.
    :return: One complete 32-byte short directory entry.
    :raises TypeError: If the short name is not bytes.
    :raises ValueError: If a field cannot be represented as an active FAT32 file entry.
    """
    if not isinstance(raw_short_name, bytes):
        raise TypeError("FAT32 short name must be bytes.")
    if len(raw_short_name) != 11:
        raise ValueError("FAT32 short name must contain exactly 11 bytes.")

    base = raw_short_name[:8]
    extension = raw_short_name[8:11]
    base_without_padding = base.rstrip(b" ")
    extension_without_padding = extension.rstrip(b" ")
    if not base_without_padding:
        raise ValueError("FAT32 short name base must not be empty.")
    if (
        b" " in base_without_padding
        or b" " in extension_without_padding
    ):
        raise ValueError(
            "FAT32 short name must use trailing spaces for padding."
        )

    unpadded_name = base_without_padding + extension_without_padding
    if any(
        character not in FAT32_SUPPORTED_SHORT_NAME_CHARACTERS
        for character in unpadded_name
    ):
        raise ValueError("FAT32 short name contains unsupported characters.")

    if not isinstance(attributes, int) or not 0 <= attributes <= 0xFF:
        raise ValueError("FAT32 attributes must fit within one byte.")
    if (
        attributes & FAT32_LONG_FILE_NAME_ATTRIBUTE_MASK
    ) == FAT32_LONG_FILE_NAME_ATTRIBUTE:
        raise ValueError(
            "Long file name attributes cannot be used for a short file entry."
        )
    if attributes & (
        FAT32_DIRECTORY_ATTRIBUTE | FAT32_VOLUME_ID_ATTRIBUTE
    ):
        raise ValueError(
            "FAT32 short file entry cannot be a directory or volume label."
        )
    if attributes & FAT32_RESERVED_ATTRIBUTE_MASK:
        raise ValueError(
            "FAT32 short file attributes contain reserved bits."
        )

    if file_size <= 0:
        raise ValueError("FAT32 file size must be positive.")
    if file_size > 0xFFFFFFFF:
        raise ValueError("FAT32 file size exceeds the 32-bit field size.")
    if first_cluster < 2:
        raise ValueError("FAT32 first cluster must be at least 2.")
    if first_cluster > geometry.layout.data_cluster_count + 1:
        raise ValueError("FAT32 first cluster exceeds the data region.")
    if first_cluster == geometry.boot_sector.root_directory_cluster:
        raise ValueError(
            "FAT32 file must not use the root directory cluster."
        )

    entry = bytearray(32)
    entry[0:11] = raw_short_name
    entry[11] = attributes
    entry[16:18] = FAT32_EPOCH_DATE.to_bytes(2, byteorder="little")
    entry[18:20] = FAT32_EPOCH_DATE.to_bytes(2, byteorder="little")
    entry[20:22] = (first_cluster >> 16).to_bytes(
        2,
        byteorder="little",
    )
    entry[24:26] = FAT32_EPOCH_DATE.to_bytes(2, byteorder="little")
    entry[26:28] = (first_cluster & 0xFFFF).to_bytes(
        2,
        byteorder="little",
    )
    entry[28:32] = file_size.to_bytes(4, byteorder="little")
    return bytes(entry)


def build_fat32_root_directory_cluster(
    geometry: Fat32ImageGeometry,
    entries: tuple[bytes, ...],
) -> bytes:
    """
    Build one root-directory cluster from FAT32 directory entries.

    :param geometry: Calculated FAT32 disk-image geometry.
    :param entries: Complete 32-byte directory entries in directory order.
    :return: One complete root-directory cluster.
    :raises TypeError: If the entries container or an entry has an invalid type.
    :raises ValueError: If an entry or the root-directory cluster is invalid.
    """
    if not isinstance(entries, tuple):
        raise TypeError("FAT32 directory entries must be a tuple.")

    cluster_size_bytes = geometry.layout.cluster_size_bytes
    if (
        cluster_size_bytes <= 0
        or cluster_size_bytes % FAT32_DIRECTORY_ENTRY_SIZE != 0
    ):
        raise ValueError(
            "FAT32 root directory cluster size must be a positive multiple "
            "of 32 bytes."
        )

    entry_capacity = cluster_size_bytes // FAT32_DIRECTORY_ENTRY_SIZE
    if len(entries) > entry_capacity:
        raise ValueError(
            "FAT32 directory entries exceed the root directory cluster "
            "capacity."
        )

    directory_cluster = bytearray(cluster_size_bytes)
    seen_short_names: set[bytes] = set()
    for entry_index, entry in enumerate(entries):
        if not isinstance(entry, bytes):
            raise TypeError("FAT32 directory entry must be bytes.")
        if len(entry) != FAT32_DIRECTORY_ENTRY_SIZE:
            raise ValueError(
                "FAT32 directory entry must contain exactly 32 bytes."
            )

        parsed_entry = parse_fat32_short_directory_entry(entry)
        if parsed_entry.raw_short_name in seen_short_names:
            raise ValueError(
                "FAT32 root directory contains duplicate short names."
            )
        seen_short_names.add(parsed_entry.raw_short_name)

        entry_offset = entry_index * FAT32_DIRECTORY_ENTRY_SIZE
        entry_end = entry_offset + FAT32_DIRECTORY_ENTRY_SIZE
        directory_cluster[entry_offset:entry_end] = entry

    return bytes(directory_cluster)
