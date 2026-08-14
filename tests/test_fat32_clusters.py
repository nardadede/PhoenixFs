import pytest

from src.phoenixFs.fat32.clusters import read_cluster
from src.phoenixFs.fat32.layout import Fat32Layout


def _build_layout() -> Fat32Layout:
    return Fat32Layout(
        volume_start_byte_offset=0,
        fat_start_byte_offset=0,
        data_start_byte_offset=4,
        cluster_size_bytes=4,
        data_cluster_count=3,
    )


def test_read_cluster_reads_first_data_cluster():
    disk_data = b"HEADAAAABBBBCCCC"

    assert read_cluster(disk_data, _build_layout(), 2) == b"AAAA"


def test_read_cluster_reads_later_cluster():
    disk_data = b"HEADAAAABBBBCCCC"

    assert read_cluster(disk_data, _build_layout(), 3) == b"BBBB"


def test_read_cluster_allows_last_cluster_to_end_at_disk_boundary():
    disk_data = b"HEADAAAABBBBCCCC"

    assert read_cluster(disk_data, _build_layout(), 4) == b"CCCC"


@pytest.mark.parametrize("cluster_number", [1, 5])
def test_read_cluster_rejects_cluster_outside_data_region(cluster_number):
    with pytest.raises(ValueError, match="FAT32 cluster number"):
        read_cluster(b"HEADAAAABBBBCCCC", _build_layout(), cluster_number)


def test_read_cluster_rejects_truncated_cluster_data():
    disk_data = b"HEADAAAABBBBCCC"

    with pytest.raises(EOFError, match="exceeds the disk image size"):
        read_cluster(disk_data, _build_layout(), 4)
