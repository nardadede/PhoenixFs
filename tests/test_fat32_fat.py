import pytest

from src.phoenixFs.fat32.fat import (
    Fat32EntryKind,
    classify_fat32_entry,
    read_fat32_cluster_chain,
    read_fat32_entry,
)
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
    return _build_disk_with_entries({cluster_number: entry_value})


def _build_disk_with_entries(entries: dict[int, int]) -> bytes:
    data = bytearray(28)
    for cluster_number, entry_value in entries.items():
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


@pytest.mark.parametrize("entry_value", [-1, 0x10000000])
def test_classify_fat32_entry_rejects_value_outside_28_bits(entry_value):
    with pytest.raises(ValueError, match="fit within 28 bits"):
        classify_fat32_entry(entry_value)


def test_classify_fat32_entry_identifies_free_entry():
    assert classify_fat32_entry(0) is Fat32EntryKind.FREE


@pytest.mark.parametrize("entry_value", [2, 0x0FFFFFEF])
def test_classify_fat32_entry_identifies_next_cluster(entry_value):
    assert classify_fat32_entry(entry_value) is Fat32EntryKind.NEXT_CLUSTER


@pytest.mark.parametrize("entry_value", [1, 0x0FFFFFF0, 0x0FFFFFF6])
def test_classify_fat32_entry_identifies_reserved_values(entry_value):
    assert classify_fat32_entry(entry_value) is Fat32EntryKind.RESERVED


def test_classify_fat32_entry_identifies_bad_cluster():
    assert classify_fat32_entry(0x0FFFFFF7) is Fat32EntryKind.BAD_CLUSTER


@pytest.mark.parametrize("entry_value", [0x0FFFFFF8, 0x0FFFFFFF])
def test_classify_fat32_entry_identifies_end_of_chain(entry_value):
    assert classify_fat32_entry(entry_value) is Fat32EntryKind.END_OF_CHAIN


def test_read_fat32_cluster_chain_returns_ordered_cluster_numbers():
    disk_data = _build_disk_with_entries(
        {
            2: 4,
            4: 5,
            5: 0x0FFFFFF8,
        }
    )

    assert read_fat32_cluster_chain(disk_data, _build_layout(), 2) == (2, 4, 5)


def test_read_fat32_cluster_chain_supports_single_cluster_chain():
    disk_data = _build_disk_with_entry(3, 0x0FFFFFFF)

    assert read_fat32_cluster_chain(disk_data, _build_layout(), 3) == (3,)


def test_read_fat32_cluster_chain_rejects_cycle():
    disk_data = _build_disk_with_entries({2: 4, 4: 2})

    with pytest.raises(ValueError, match="contains a cycle"):
        read_fat32_cluster_chain(disk_data, _build_layout(), 2)


def test_read_fat32_cluster_chain_rejects_free_entry():
    disk_data = _build_disk_with_entry(2, 0)

    with pytest.raises(ValueError, match="reaches a free cluster"):
        read_fat32_cluster_chain(disk_data, _build_layout(), 2)


@pytest.mark.parametrize("entry_value", [1, 0x0FFFFFF0, 0x0FFFFFF6])
def test_read_fat32_cluster_chain_rejects_reserved_entry(entry_value):
    disk_data = _build_disk_with_entry(2, entry_value)

    with pytest.raises(ValueError, match="reaches a reserved entry"):
        read_fat32_cluster_chain(disk_data, _build_layout(), 2)


def test_read_fat32_cluster_chain_rejects_bad_cluster():
    disk_data = _build_disk_with_entry(2, 0x0FFFFFF7)

    with pytest.raises(ValueError, match="reaches a bad cluster"):
        read_fat32_cluster_chain(disk_data, _build_layout(), 2)


def test_read_fat32_cluster_chain_rejects_next_cluster_outside_data_region():
    disk_data = _build_disk_with_entry(2, 6)

    with pytest.raises(ValueError, match="points outside the data region"):
        read_fat32_cluster_chain(disk_data, _build_layout(), 2)
