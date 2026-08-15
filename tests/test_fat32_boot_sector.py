import pytest

from src.phoenixFs.fat32.boot_sector import (
    Fat32BootSector,
    parse_fat32_boot_sector,
    read_fat32_partition_boot_sector,
)
from src.phoenixFs.partition.mbr import MbrPartitionEntry


def _build_fat32_boot_sector_bytes(
    total_sectors: int = 1_000_000,
) -> bytes:
    data = bytearray(512)
    data[11:13] = (512).to_bytes(2, byteorder="little")
    data[13] = 8
    data[14:16] = (32).to_bytes(2, byteorder="little")
    data[16] = 2
    data[17:19] = (0).to_bytes(2, byteorder="little")
    data[19:21] = (0).to_bytes(2, byteorder="little")
    data[22:24] = (0).to_bytes(2, byteorder="little")
    data[32:36] = total_sectors.to_bytes(4, byteorder="little")
    data[36:40] = (1_000).to_bytes(4, byteorder="little")
    data[42:44] = (0).to_bytes(2, byteorder="little")
    data[44:48] = (2).to_bytes(4, byteorder="little")
    data[510:512] = b"\x55\xAA"
    return bytes(data)


def _replace_little_endian(
    data: bytes,
    offset: int,
    size: int,
    value: int,
) -> bytes:
    changed = bytearray(data)
    changed[offset : offset + size] = value.to_bytes(size, byteorder="little")
    return bytes(changed)


def test_parse_fat32_boot_sector_returns_expected_fields():
    result = parse_fat32_boot_sector(_build_fat32_boot_sector_bytes())

    assert result == Fat32BootSector(
        bytes_per_sector=512,
        sectors_per_cluster=8,
        reserved_sector_count=32,
        fat_count=2,
        total_sectors=1_000_000,
        sectors_per_fat=1_000,
        root_directory_cluster=2,
    )


@pytest.mark.parametrize("bytes_per_sector", [512, 1024, 2048, 4096])
def test_parse_fat32_boot_sector_accepts_supported_sector_sizes(
    bytes_per_sector,
):
    data = _replace_little_endian(
        _build_fat32_boot_sector_bytes(),
        offset=11,
        size=2,
        value=bytes_per_sector,
    )

    assert parse_fat32_boot_sector(data).bytes_per_sector == bytes_per_sector


@pytest.mark.parametrize(
    "sectors_per_cluster",
    [1, 2, 4, 8, 16, 32, 64, 128],
)
def test_parse_fat32_boot_sector_accepts_supported_cluster_sizes(
    sectors_per_cluster,
):
    data = _replace_little_endian(
        _build_fat32_boot_sector_bytes(),
        offset=13,
        size=1,
        value=sectors_per_cluster,
    )

    result = parse_fat32_boot_sector(data)

    assert result.sectors_per_cluster == sectors_per_cluster


def test_parse_fat32_boot_sector_accepts_single_fat():
    data = _replace_little_endian(
        _build_fat32_boot_sector_bytes(),
        offset=16,
        size=1,
        value=1,
    )

    assert parse_fat32_boot_sector(data).fat_count == 1


def test_parse_fat32_boot_sector_rejects_truncated_data():
    with pytest.raises(EOFError, match="at least 512 bytes"):
        parse_fat32_boot_sector(b"\x00" * 511)


def test_parse_fat32_boot_sector_rejects_invalid_signature():
    data = bytearray(_build_fat32_boot_sector_bytes())
    data[510:512] = b"\x00\x00"

    with pytest.raises(ValueError, match="signature"):
        parse_fat32_boot_sector(bytes(data))


@pytest.mark.parametrize(
    ("offset", "size", "value", "message"),
    [
        (11, 2, 256, "bytes per sector"),
        (13, 1, 3, "sectors per cluster"),
        (14, 2, 0, "Reserved sector count"),
        (16, 1, 3, "FAT count"),
        (17, 2, 1, "root entry count"),
        (19, 2, 1, "32-bit field"),
        (22, 2, 1, "16-bit FAT size"),
        (32, 4, 0, "total sector count"),
        (36, 4, 0, "sectors per FAT"),
        (42, 2, 1, "file system version"),
        (44, 4, 1, "root directory cluster"),
    ],
)
def test_parse_fat32_boot_sector_rejects_invalid_fields(
    offset,
    size,
    value,
    message,
):
    data = _replace_little_endian(
        _build_fat32_boot_sector_bytes(),
        offset,
        size,
        value,
    )

    with pytest.raises(ValueError, match=message):
        parse_fat32_boot_sector(data)


@pytest.mark.parametrize("partition_type", [0x0B, 0x0C])
def test_read_fat32_partition_boot_sector_reads_supported_partition_types(
    partition_type,
):
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=partition_type,
        start_lba=2,
        sector_count=2,
    )
    disk_data = (
        b"\x00" * 1024
        + _build_fat32_boot_sector_bytes(total_sectors=2)
        + b"\x00" * 512
    )

    assert read_fat32_partition_boot_sector(disk_data, entry) == Fat32BootSector(
        bytes_per_sector=512,
        sectors_per_cluster=8,
        reserved_sector_count=32,
        fat_count=2,
        total_sectors=2,
        sectors_per_fat=1_000,
        root_directory_cluster=2,
    )


def test_read_fat32_partition_boot_sector_rejects_unsupported_partition_type():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x07,
        start_lba=1,
        sector_count=2,
    )

    with pytest.raises(ValueError, match="not supported as FAT32"):
        read_fat32_partition_boot_sector(b"\x00" * 1536, entry)


def test_read_fat32_partition_boot_sector_rejects_partition_beyond_disk():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=2,
        sector_count=3,
    )

    with pytest.raises(EOFError, match="exceeds the disk image size"):
        read_fat32_partition_boot_sector(b"\x00" * 2048, entry)


def test_read_fat32_partition_boot_sector_rejects_boot_sector_beyond_partition():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=1,
        sector_count=1,
    )

    with pytest.raises(EOFError, match="exceeds the partition boundary"):
        read_fat32_partition_boot_sector(
            b"\x00" * 1024,
            entry,
            logical_sector_size=256,
        )


def test_read_fat32_partition_boot_sector_accepts_exact_partition_boundary():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=1,
        sector_count=1,
    )
    disk_data = (
        b"\x00" * 512
        + _build_fat32_boot_sector_bytes(total_sectors=1)
    )

    result = read_fat32_partition_boot_sector(disk_data, entry)

    assert result.bytes_per_sector == 512


def test_read_fat32_partition_boot_sector_rejects_volume_beyond_partition():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=1,
        sector_count=1,
    )
    disk_data = (
        b"\x00" * 512
        + _build_fat32_boot_sector_bytes(total_sectors=2)
    )

    with pytest.raises(ValueError, match="volume exceeds the MBR partition"):
        read_fat32_partition_boot_sector(disk_data, entry)


def test_read_fat32_partition_boot_sector_rejects_invalid_boot_sector():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0B,
        start_lba=1,
        sector_count=1,
    )

    with pytest.raises(ValueError, match="signature"):
        read_fat32_partition_boot_sector(b"\x00" * 1024, entry)
