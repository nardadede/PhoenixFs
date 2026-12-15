from collections.abc import Iterator
from dataclasses import dataclass
from struct import iter_unpack

from .clusters import read_cluster
from .fat import Fat32EntryKind, classify_fat32_entry, read_fat32_entry
from .layout import Fat32Layout

@dataclass(frozen=True, slots=True)
class Fat32ClusterCandidate:
    cluster_number: int
    data: bytes

def iter_free_fat32_clusters(
    disk_data: bytes,
    layout: Fat32Layout,
) -> Iterator[Fat32ClusterCandidate]:
    """
    Yield free FAT32 data clusters as recovery candidates.

    :param disk_data: Complete disk image bytes.
    :param layout: Calculated FAT32 volume layout.
    :return: An iterator of free clusters and their data.
    :raises EOFError: If a required FAT entry or cluster is incomplete.
    """
    for cluster_number in range(2, layout.data_cluster_count + 2):
        entry_value = read_fat32_entry(
            disk_data=disk_data,
            layout=layout,
            cluster_number=cluster_number,
        )
        entry_type = classify_fat32_entry(entry_value)
        if entry_type is not Fat32EntryKind.FREE:
            continue
        cluster_data = read_cluster(
            disk_data=disk_data,
            layout=layout,
            cluster_number=cluster_number,
        )
        yield Fat32ClusterCandidate(
            cluster_number=cluster_number,
            data=cluster_data,
        )

def iter_nonzero_free_fat32_clusters(
    disk_data: bytes,
    layout: Fat32Layout,
) -> Iterator[Fat32ClusterCandidate]:
    """
    Yield free FAT32 clusters containing at least one non-zero byte.

    :param disk_data: Complete disk image bytes.
    :param layout: Calculated FAT32 volume layout.
    :return: An iterator of non-zero free cluster candidates.
    :raises EOFError: If a required FAT entry or cluster is incomplete.
    """
    free_clusters = iter_free_fat32_clusters(
        disk_data=disk_data,
        layout=layout,
    )
    zeros = bytes(layout.cluster_size_bytes)
    for candidate in free_clusters:
        if candidate.data == zeros:
            continue
        yield candidate


def iter_free_runs(disk_data: bytes, layout: Fat32Layout) -> Iterator[tuple[int, int]]:
    """Yield half-open byte ranges of consecutive free clusters, in FAT order."""
    size = layout.cluster_size_bytes
    offset = layout.data_start_byte_offset
    end = offset + layout.data_cluster_count * size
    if end > len(disk_data):
        raise EOFError("FAT32 data region exceeds the disk image size.")
    start = offset
    fat = layout.fat_start_byte_offset + 8
    stop = fat + 4 * layout.data_cluster_count
    for pos in range(fat, stop, 65536):
        chunk = disk_data[pos:min(pos + 65536, stop)]
        for (value,) in iter_unpack("<I", chunk):
            if value & 0x0FFFFFFF:
                if start < offset:
                    yield start, offset
                start = offset + size
            offset += size
    if start < end:
        yield start, end
