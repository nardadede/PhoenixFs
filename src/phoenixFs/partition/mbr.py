from dataclasses import dataclass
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
    :raises ValueError: If the MBR signature is invalid.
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
        if partition_type == 0 or sector_count == 0:
            continue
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