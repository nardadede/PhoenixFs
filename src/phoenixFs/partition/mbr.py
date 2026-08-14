from dataclasses import dataclass

FAT32_PARTITION_TYPES = frozenset({0x0B, 0x0C})
GPT_PROTECTIVE_PARTITION_TYPE = 0xEE


@dataclass(frozen=True, slots=True)
class MbrPartitionEntry:
    entry_index: int
    bootable: bool
    partition_type: int
    start_lba: int
    sector_count: int

def parse_mbr_partition_table(
    data: bytes,
) -> tuple[MbrPartitionEntry, ...]:
    """
    Parse the four primary partition entries in a legacy MBR.

    :param data: Bytes beginning at LBA 0 of an MBR disk.
    :return: Non-empty MBR partition entries in table order.
    :raises EOFError: If fewer than 512 bytes are available.
    :raises ValueError: If the MBR signature or a partition entry is invalid.
    """
    if len(data) < 512:
        raise EOFError("MBR must contain at least 512 bytes.")
    if data[510:512] != b"\x55\xAA":
        raise ValueError("MBR signature must be 0x55AA.")

    entries: list[MbrPartitionEntry] = []
    for entry_index in range(4):
        entry_offset = 446 + entry_index * 16
        boot_indicator = data[entry_offset]
        partition_type = data[entry_offset + 4]
        start_lba = int.from_bytes(data[entry_offset + 8 : entry_offset + 12], byteorder="little")
        sector_count = int.from_bytes(data[entry_offset + 12 : entry_offset + 16], byteorder="little")
        if boot_indicator not in (0x00, 0x80):
            raise ValueError("Invalid MBR boot indicator.")

        if partition_type == 0 and start_lba == 0 and sector_count == 0:
            continue

        if partition_type == 0:
            raise ValueError("MBR partition type must be non-zero.")
        if sector_count == 0:
            raise ValueError("MBR partition sector count must be positive.")
        if start_lba == 0:
            raise ValueError("MBR partition start LBA must be positive.")

        bootable = boot_indicator == 0x80
        entry = MbrPartitionEntry(
            entry_index=entry_index,
            bootable=bootable,
            partition_type=partition_type,
            start_lba=start_lba,
            sector_count=sector_count,
        )
        entries.append(entry)
    return tuple(entries)

def find_fat32_partition_entries(
    entries: tuple[MbrPartitionEntry, ...],
) -> tuple[MbrPartitionEntry, ...]:
    """
    Find FAT32 partition entries in a parsed legacy MBR.

    :param entries: Non-empty MBR partition entries.
    :return: FAT32 partition entries in their original table order.
    :raises ValueError: If a GPT protective partition is present.
    """
    fat32_entries: list[MbrPartitionEntry] = []
    for entry in entries:
        if entry.partition_type == GPT_PROTECTIVE_PARTITION_TYPE:
            raise ValueError("GPT partition tables are not supported.")
        if entry.partition_type not in FAT32_PARTITION_TYPES:
            continue
        fat32_entries.append(entry)
    return tuple(fat32_entries)

def partition_start_byte_offset(
    entry: MbrPartitionEntry,
    logical_sector_size: int,
) -> int:
    """
    Calculate the byte offset where an MBR partition begins.

    :param entry: MBR partition entry containing the starting LBA.
    :param logical_sector_size: Number of bytes in one disk logical sector.
    :return: Partition start offset in bytes from the beginning of the disk.
    :raises ValueError: If the start LBA or logical sector size is invalid.
    """
    if entry.start_lba <= 0:
        raise ValueError("Partition start LBA must be positive.")
    if logical_sector_size <= 0:
        raise ValueError("Logical sector size must be positive.")
    return entry.start_lba * logical_sector_size


def get_partition_byte_range(
    entry: MbrPartitionEntry,
    disk_size: int,
    logical_sector_size: int = 512,
) -> tuple[int, int]:
    """
    Calculate the byte range occupied by an MBR partition.

    :param entry: MBR partition entry containing its start and size.
    :param disk_size: Total size of the disk image in bytes.
    :param logical_sector_size: Number of bytes in one logical sector.
    :return: Partition start and exclusive end byte offsets.
    :raises ValueError: If a size or partition field is invalid.
    :raises EOFError: If the partition exceeds the disk image.
    """
    if disk_size < 0:
        raise ValueError("Disk size must not be negative.")
    if entry.sector_count <= 0:
        raise ValueError("Partition sector count must be positive.")
    partition_start = partition_start_byte_offset(
        entry=entry, 
        logical_sector_size=logical_sector_size
    )
    partition_size = entry.sector_count * logical_sector_size
    partition_end = partition_start + partition_size
    if partition_end > disk_size:
        raise EOFError("Partition exceeds the disk image size.")
    return (partition_start, partition_end)
