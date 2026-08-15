from dataclasses import FrozenInstanceError

import pytest

from src.phoenixFs.fat32.layout import Fat32Layout
from src.phoenixFs.fat32.unallocated import (
    Fat32ClusterCandidate,
    iter_free_fat32_clusters,
    iter_nonzero_free_fat32_clusters,
)


def _build_layout(data_cluster_count: int = 4) -> Fat32Layout:
    return Fat32Layout(
        volume_start_byte_offset=0,
        fat_start_byte_offset=0,
        data_start_byte_offset=32,
        cluster_size_bytes=4,
        data_cluster_count=data_cluster_count,
    )


def _build_disk(
    layout: Fat32Layout,
    *,
    entries: dict[int, int],
    cluster_data: dict[int, bytes] | None = None,
) -> bytes:
    disk_data = bytearray(
        layout.data_start_byte_offset
        + layout.data_cluster_count * layout.cluster_size_bytes
    )
    for cluster_number, entry_value in entries.items():
        entry_offset = layout.fat_start_byte_offset + cluster_number * 4
        disk_data[entry_offset : entry_offset + 4] = entry_value.to_bytes(
            4,
            byteorder="little",
        )
    for cluster_number, data in (cluster_data or {}).items():
        if len(data) != layout.cluster_size_bytes:
            raise ValueError("Test cluster data must fill exactly one cluster.")
        cluster_offset = (
            layout.data_start_byte_offset
            + (cluster_number - 2) * layout.cluster_size_bytes
        )
        disk_data[
            cluster_offset : cluster_offset + layout.cluster_size_bytes
        ] = data
    return bytes(disk_data)


def test_fat32_cluster_candidate_has_value_semantics_and_is_immutable():
    candidate = Fat32ClusterCandidate(cluster_number=2, data=b"DATA")
    equal_candidate = Fat32ClusterCandidate(cluster_number=2, data=b"DATA")

    assert candidate == equal_candidate
    assert hash(candidate) == hash(equal_candidate)
    with pytest.raises(FrozenInstanceError):
        candidate.data = b"EDIT"


def test_iter_free_fat32_clusters_yields_cluster_number_and_data():
    layout = _build_layout(data_cluster_count=3)
    disk_data = _build_disk(
        layout,
        entries={2: 0x0FFFFFF8, 3: 0, 4: 0x0FFFFFF8},
        cluster_data={3: b"FREE"},
    )

    assert list(iter_free_fat32_clusters(disk_data, layout)) == [
        Fat32ClusterCandidate(cluster_number=3, data=b"FREE")
    ]


@pytest.mark.parametrize(
    "entry_value",
    [2, 0x0FFFFFF0, 0x0FFFFFF7, 0x0FFFFFF8],
    ids=["allocated", "reserved", "bad", "end-of-chain"],
)
def test_iter_free_fat32_clusters_skips_non_free_entries(entry_value):
    layout = _build_layout(data_cluster_count=1)
    disk_data = _build_disk(layout, entries={2: entry_value})

    assert list(iter_free_fat32_clusters(disk_data, layout)) == []


def test_iter_free_fat32_clusters_preserves_numeric_cluster_order():
    layout = _build_layout(data_cluster_count=4)
    disk_data = _build_disk(
        layout,
        entries={2: 0, 3: 0x0FFFFFF8, 4: 0, 5: 0},
        cluster_data={2: b"TWO!", 4: b"FOUR", 5: b"FIVE"},
    )

    assert list(iter_free_fat32_clusters(disk_data, layout)) == [
        Fat32ClusterCandidate(cluster_number=2, data=b"TWO!"),
        Fat32ClusterCandidate(cluster_number=4, data=b"FOUR"),
        Fat32ClusterCandidate(cluster_number=5, data=b"FIVE"),
    ]


def test_iter_free_fat32_clusters_returns_empty_iterator_when_none_are_free():
    layout = _build_layout(data_cluster_count=4)
    disk_data = _build_disk(
        layout,
        entries={
            2: 3,
            3: 0x0FFFFFF8,
            4: 0x0FFFFFF0,
            5: 0x0FFFFFF7,
        },
    )

    assert list(iter_free_fat32_clusters(disk_data, layout)) == []


def test_iter_free_fat32_clusters_includes_last_data_cluster():
    layout = _build_layout(data_cluster_count=3)
    disk_data = _build_disk(
        layout,
        entries={2: 0x0FFFFFF8, 3: 0x0FFFFFF7, 4: 0},
        cluster_data={4: b"LAST"},
    )

    assert list(iter_free_fat32_clusters(disk_data, layout)) == [
        Fat32ClusterCandidate(cluster_number=4, data=b"LAST")
    ]


def test_iter_free_fat32_clusters_raises_for_truncated_fat_entry_lazily():
    layout = _build_layout(data_cluster_count=2)
    disk_data = bytearray(15)
    disk_data[8:12] = (0x0FFFFFF8).to_bytes(4, byteorder="little")

    candidates = iter_free_fat32_clusters(bytes(disk_data), layout)

    assert iter(candidates) is candidates
    with pytest.raises(EOFError, match="FAT32 entry exceeds the disk image size"):
        next(candidates)


def test_iter_free_fat32_clusters_raises_for_truncated_free_cluster():
    layout = _build_layout(data_cluster_count=1)
    disk_data = bytes(layout.data_start_byte_offset + 3)

    with pytest.raises(EOFError, match="FAT32 cluster exceeds the disk image size"):
        list(iter_free_fat32_clusters(disk_data, layout))


def test_iter_nonzero_free_fat32_clusters_skips_all_zero_free_cluster():
    layout = _build_layout(data_cluster_count=2)
    disk_data = _build_disk(
        layout,
        entries={2: 0, 3: 0},
        cluster_data={3: b"KEEP"},
    )

    assert list(iter_nonzero_free_fat32_clusters(disk_data, layout)) == [
        Fat32ClusterCandidate(cluster_number=3, data=b"KEEP")
    ]


def test_iter_nonzero_free_fat32_clusters_yields_data_unchanged_and_in_order():
    layout = _build_layout(data_cluster_count=4)
    disk_data = _build_disk(
        layout,
        entries={2: 0, 3: 0x0FFFFFF8, 4: 0, 5: 0},
        cluster_data={
            2: b"\x00A\x00B",
            4: b"FOUR",
            5: b"\x01\x02\x03\x04",
        },
    )

    assert list(iter_nonzero_free_fat32_clusters(disk_data, layout)) == [
        Fat32ClusterCandidate(cluster_number=2, data=b"\x00A\x00B"),
        Fat32ClusterCandidate(cluster_number=4, data=b"FOUR"),
        Fat32ClusterCandidate(cluster_number=5, data=b"\x01\x02\x03\x04"),
    ]


def test_iter_nonzero_free_fat32_clusters_skips_non_free_nonzero_cluster():
    layout = _build_layout(data_cluster_count=2)
    disk_data = _build_disk(
        layout,
        entries={2: 0x0FFFFFF8, 3: 0},
        cluster_data={2: b"USED", 3: b"FREE"},
    )

    assert list(iter_nonzero_free_fat32_clusters(disk_data, layout)) == [
        Fat32ClusterCandidate(cluster_number=3, data=b"FREE")
    ]


def test_iter_nonzero_free_fat32_clusters_returns_empty_when_none_match():
    layout = _build_layout(data_cluster_count=3)
    disk_data = _build_disk(
        layout,
        entries={2: 0, 3: 0, 4: 0x0FFFFFF7},
        cluster_data={4: b"DATA"},
    )

    assert list(iter_nonzero_free_fat32_clusters(disk_data, layout)) == []


def test_iter_nonzero_free_fat32_clusters_propagates_eof_error_lazily():
    layout = _build_layout(data_cluster_count=1)
    disk_data = bytes(layout.data_start_byte_offset + 3)

    candidates = iter_nonzero_free_fat32_clusters(disk_data, layout)

    assert iter(candidates) is candidates
    with pytest.raises(EOFError, match="FAT32 cluster exceeds the disk image size"):
        next(candidates)
