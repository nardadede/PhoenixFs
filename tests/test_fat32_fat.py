import pytest

from src.phoenixFs.fat32.fat import read_fat32_entry
from src.phoenixFs.fat32.layout import Fat32Layout


def _build_layout() -> Fat32Layout:
    return Fat32Layout(
        volume_start_byte_offset=0,
        fat_start_byte_offset=4,
        data_start_byte_offset=64,
        cluster_size_bytes=4,
        data_cluster_count=4,
    )


def _build_disk_with_entry(cluster_number: int, entry_value: int) -> bytes:
    data = bytearray(28)
    entry_offset = 4 + cluster_number * 4
    data[entry_offset : entry_offset + 4] = entry_value.to_bytes(
        4,
        byteorder="little",
    )
    return bytes(data)


def test_read_fat32_entry_reads_little_endian_value():
    disk_data = _build_disk_with_entry(2, 0x01234567)

    assert read_fat32_entry(disk_data, _build_layout(), 2) == 0x01234567


def test_read_fat32_entry_removes_reserved_high_four_bits():
    disk_data = _build_disk_with_entry(3, 0xF1234567)

    assert read_fat32_entry(disk_data, _build_layout(), 3) == 0x01234567


def test_read_fat32_entry_allows_last_data_cluster():
    disk_data = _build_disk_with_entry(5, 0x0FFFFFF8)

    assert read_fat32_entry(disk_data, _build_layout(), 5) == 0x0FFFFFF8


@pytest.mark.parametrize("cluster_number", [-1, 0, 1])
def test_read_fat32_entry_rejects_reserved_cluster_numbers(cluster_number):
    with pytest.raises(ValueError, match="must be at least 2"):
        read_fat32_entry(b"\x00" * 28, _build_layout(), cluster_number)


def test_read_fat32_entry_rejects_cluster_beyond_data_region():
    with pytest.raises(ValueError, match="exceeds the data region"):
        read_fat32_entry(b"\x00" * 28, _build_layout(), 6)


def test_read_fat32_entry_rejects_truncated_entry():
    with pytest.raises(EOFError, match="exceeds the disk image size"):
        read_fat32_entry(b"\x00" * 15, _build_layout(), 2)


def test_read_fat32_entry_allows_entry_to_end_at_disk_boundary():
    data = bytearray(16)
    data[12:16] = (0x00000003).to_bytes(4, byteorder="little")

    assert read_fat32_entry(bytes(data), _build_layout(), 2) == 3
