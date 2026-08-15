import pytest

from src.phoenixFs.fat32.files import read_fat32_file_data
from src.phoenixFs.fat32.layout import Fat32Layout


def _build_layout() -> Fat32Layout:
    return Fat32Layout(
        volume_start_byte_offset=0,
        fat_start_byte_offset=0,
        data_start_byte_offset=64,
        cluster_size_bytes=4,
        data_cluster_count=4,
    )


def _build_disk(
    fat_entries: dict[int, int],
    cluster_data: dict[int, bytes],
) -> bytes:
    data = bytearray(80)

    for cluster_number, entry_value in fat_entries.items():
        entry_offset = cluster_number * 4
        data[entry_offset : entry_offset + 4] = entry_value.to_bytes(
            4,
            byteorder="little",
        )

    for cluster_number, content in cluster_data.items():
        if len(content) != 4:
            raise ValueError("Test cluster content must contain exactly 4 bytes.")
        cluster_offset = 64 + (cluster_number - 2) * 4
        data[cluster_offset : cluster_offset + 4] = content

    return bytes(data)


def test_read_fat32_file_data_reads_single_cluster_and_removes_slack():
    disk_data = _build_disk(
        fat_entries={2: 0x0FFFFFF8},
        cluster_data={2: b"ABCZ"},
    )

    assert read_fat32_file_data(
        disk_data,
        _build_layout(),
        first_cluster=2,
        file_size=3,
    ) == b"ABC"


def test_read_fat32_file_data_follows_fragmented_cluster_order():
    disk_data = _build_disk(
        fat_entries={2: 5, 5: 3, 3: 0x0FFFFFFF},
        cluster_data={
            2: b"AAAA",
            5: b"BBBB",
            3: b"CCZZ",
        },
    )

    assert read_fat32_file_data(
        disk_data,
        _build_layout(),
        first_cluster=2,
        file_size=10,
    ) == b"AAAABBBBCC"


def test_read_fat32_file_data_preserves_exact_cluster_multiple():
    disk_data = _build_disk(
        fat_entries={2: 4, 4: 0x0FFFFFF8},
        cluster_data={2: b"ABCD", 4: b"EFGH"},
    )

    assert read_fat32_file_data(
        disk_data,
        _build_layout(),
        first_cluster=2,
        file_size=8,
    ) == b"ABCDEFGH"


def test_read_fat32_file_data_returns_empty_bytes_for_empty_file():
    assert read_fat32_file_data(
        b"",
        _build_layout(),
        first_cluster=0,
        file_size=0,
    ) == b""


def test_read_fat32_file_data_rejects_empty_file_with_data_cluster():
    with pytest.raises(ValueError, match="must have first cluster 0"):
        read_fat32_file_data(
            b"",
            _build_layout(),
            first_cluster=2,
            file_size=0,
        )


def test_read_fat32_file_data_rejects_negative_file_size():
    with pytest.raises(ValueError, match="must not be negative"):
        read_fat32_file_data(
            b"",
            _build_layout(),
            first_cluster=0,
            file_size=-1,
        )


def test_read_fat32_file_data_rejects_chain_shorter_than_file_size():
    disk_data = _build_disk(
        fat_entries={2: 0x0FFFFFF8},
        cluster_data={2: b"ABCD"},
    )

    with pytest.raises(EOFError, match="shorter than the file size"):
        read_fat32_file_data(
            disk_data,
            _build_layout(),
            first_cluster=2,
            file_size=5,
        )


def test_read_fat32_file_data_rejects_chain_longer_than_file_size():
    disk_data = _build_disk(
        fat_entries={2: 3, 3: 0x0FFFFFF8},
        cluster_data={2: b"ABCD", 3: b"EFGH"},
    )

    with pytest.raises(ValueError, match="longer than the file size requires"):
        read_fat32_file_data(
            disk_data,
            _build_layout(),
            first_cluster=2,
            file_size=4,
        )


@pytest.mark.parametrize("first_cluster", [0, 1])
def test_read_fat32_file_data_propagates_invalid_first_cluster(
    first_cluster,
):
    with pytest.raises(ValueError, match="must be at least 2"):
        read_fat32_file_data(
            b"\x00" * 80,
            _build_layout(),
            first_cluster=first_cluster,
            file_size=1,
        )


def test_read_fat32_file_data_rejects_truncated_cluster_bytes():
    disk_data = _build_disk(
        fat_entries={2: 0x0FFFFFF8},
        cluster_data={2: b"ABCD"},
    )[:67]

    with pytest.raises(EOFError, match="cluster exceeds the disk image size"):
        read_fat32_file_data(
            disk_data,
            _build_layout(),
            first_cluster=2,
            file_size=4,
        )
