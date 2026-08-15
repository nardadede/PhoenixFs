from collections.abc import Iterator
from dataclasses import dataclass

from ..fat32.boot_sector import (
    Fat32BootSector,
    read_fat32_partition_boot_sector,
)
from ..fat32.deleted import (
    find_deleted_jpeg_entries,
    is_deleted_jpeg_entry,
)
from ..fat32.directory import (
    Fat32DirectoryEntry,
    read_fat32_directory_data,
)
from ..fat32.layout import (
    Fat32Layout,
    calculate_fat32_layout,
)
from ..fat32.unallocated import (
    Fat32ClusterCandidate,
    iter_nonzero_free_fat32_clusters,
)
from ..jpeg.parser import BaselineJpegInfo
from ..partition.mbr import (
    MbrPartitionEntry,
    partition_start_byte_offset,
)
from .search import iter_parseable_jpeg_candidates


@dataclass(frozen=True, slots=True)
class Fat32JpegRecoveryCandidate:
    """Store a JPEG recovery candidate mapped to physical FAT32 clusters."""

    directory_entry: Fat32DirectoryEntry
    cluster_order: tuple[int, ...]
    jpeg_bytes: bytes
    jpeg_info: BaselineJpegInfo


def iter_deleted_fat32_jpeg_candidates(
    cluster_candidates: tuple[Fat32ClusterCandidate, ...],
    layout: Fat32Layout,
    entry: Fat32DirectoryEntry,
    max_clusters: int,
) -> Iterator[Fat32JpegRecoveryCandidate]:
    """
    Yield recoverable JPEG candidates matching a deleted FAT32 entry.

    :param cluster_candidates: Non-zero free clusters available for recovery.
    :param layout: Calculated FAT32 volume layout.
    :param entry: Deleted JPEG directory entry used as a recovery hint.
    :param max_clusters: Maximum number of clusters allowed in a recovery.
    :return: Matching JPEG recovery candidates.
    :raises ValueError: If the entry, layout, or maximum cluster count is invalid.
    """
    if max_clusters <= 0:
        raise ValueError("Maximum cluster count must be positive.")
    if layout.cluster_size_bytes <= 0:
        raise ValueError("FAT32 cluster size must be positive.")
    if not is_deleted_jpeg_entry(entry):
        raise ValueError("Entry must be a deleted JPEG candidate.")
    maximum_cluster_number = layout.data_cluster_count + 1
    if entry.first_cluster > maximum_cluster_number:
        raise ValueError("Deleted JPEG first cluster is outside the data region.")
    required_cluster_count = ((entry.file_size - 1) // layout.cluster_size_bytes) + 1
    if required_cluster_count > max_clusters:
        return
    if not any(
        candidate.cluster_number == entry.first_cluster
        for candidate in cluster_candidates
    ):
        return
    arena_blocks = [candidate.data for candidate in cluster_candidates]
    for search_candidate in iter_parseable_jpeg_candidates(
        arena_blocks=arena_blocks,
        max_blocks=required_cluster_count,
    ):
        cluster_order = tuple(
            cluster_candidates[slot_index].cluster_number
            for slot_index in search_candidate.slot_order
        )
        if cluster_order[0] != entry.first_cluster:
            continue
        if search_candidate.soi_candidate.byte_offset != 0:
            continue
        if len(cluster_order) != required_cluster_count:
            continue
        if len(search_candidate.jpeg_bytes) != entry.file_size:
            continue
        yield Fat32JpegRecoveryCandidate(
            directory_entry=entry,
            cluster_order=cluster_order,
            jpeg_bytes=search_candidate.jpeg_bytes,
            jpeg_info=search_candidate.jpeg_info,
        )


def iter_deleted_jpeg_candidates_in_directory_data(
    disk_data: bytes,
    layout: Fat32Layout,
    directory_data: bytes,
    max_clusters: int,
) -> Iterator[Fat32JpegRecoveryCandidate]:
    """
    Yield recoverable JPEG candidates for deleted entries in a FAT32 directory.

    :param disk_data: Complete disk image bytes.
    :param layout: Calculated FAT32 volume layout.
    :param directory_data: Complete bytes of a FAT32 directory.
    :param max_clusters: Maximum number of clusters allowed per recovery.
    :return: Recovery candidates for matching deleted JPEG entries.
    :raises ValueError: If the directory data or maximum cluster count is invalid.
    :raises EOFError: If required directory, FAT, or cluster data is incomplete.
    """
    if max_clusters <= 0:
        raise ValueError("Maximum cluster count must be positive.")
    if layout.cluster_size_bytes <= 0:
        raise ValueError("FAT32 cluster size must be positive.")
    deleted_entries = find_deleted_jpeg_entries(
        directory_data=directory_data,
    )
    if not deleted_entries:
        return
    cluster_candidates = tuple(
        iter_nonzero_free_fat32_clusters(
            disk_data=disk_data,
            layout=layout,
        )
    )
    for entry in deleted_entries:
        yield from iter_deleted_fat32_jpeg_candidates(
            cluster_candidates=cluster_candidates,
            layout=layout,
            entry=entry,
            max_clusters=max_clusters,
        )


def iter_deleted_jpeg_candidates_in_root_directory(
    disk_data: bytes,
    boot_sector: Fat32BootSector,
    layout: Fat32Layout,
    max_clusters: int,
) -> Iterator[Fat32JpegRecoveryCandidate]:
    """
    Yield recoverable deleted JPEGs recorded in the FAT32 root directory.

    :param disk_data: Complete disk image bytes.
    :param boot_sector: Parsed FAT32 boot-sector information.
    :param layout: Calculated FAT32 volume layout.
    :param max_clusters: Maximum number of clusters allowed per recovery.
    :return: Recovery candidates found through the root directory.
    :raises ValueError: If the layout, cluster chain, or limit is invalid.
    :raises EOFError: If required FAT, directory, or cluster data is incomplete.
    """
    if max_clusters <= 0:
        raise ValueError("Maximum cluster count must be positive.")
    if layout.cluster_size_bytes <= 0:
        raise ValueError("FAT32 cluster size must be positive.")
    root_cluster = boot_sector.root_directory_cluster
    directory_data = read_fat32_directory_data(
        disk_data=disk_data,
        layout=layout,
        first_cluster=root_cluster,
    )
    yield from iter_deleted_jpeg_candidates_in_directory_data(
        disk_data=disk_data,
        layout=layout,
        directory_data=directory_data,
        max_clusters=max_clusters,
    )


def iter_deleted_jpeg_candidates_in_fat32_partition(
    disk_data: bytes,
    partition_entry: MbrPartitionEntry,
    max_clusters: int,
    logical_sector_size: int = 512,
) -> Iterator[Fat32JpegRecoveryCandidate]:
    """
    Yield deleted JPEG recovery candidates from one MBR FAT32 partition.

    :param disk_data: Complete MBR disk image bytes.
    :param partition_entry: Selected FAT32 partition entry.
    :param max_clusters: Maximum number of clusters allowed per recovery.
    :param logical_sector_size: Number of bytes in one disk logical sector.
    :return: Recovery candidates found in the partition root directory.
    :raises ValueError: If the partition, layout, sector size, or limit is invalid.
    :raises EOFError: If required partition or FAT32 data is incomplete.
    """
    if max_clusters <= 0:
        raise ValueError("Maximum cluster count must be positive.")
    boot_sector = read_fat32_partition_boot_sector(
        disk_data=disk_data,
        entry=partition_entry,
        logical_sector_size=logical_sector_size,
    )
    volume_start = partition_start_byte_offset(
        entry=partition_entry,
        logical_sector_size=logical_sector_size,
    )
    layout = calculate_fat32_layout(
        boot_sector=boot_sector,
        volume_start_byte_offset=volume_start,
    )
    yield from iter_deleted_jpeg_candidates_in_root_directory(
        disk_data=disk_data,
        boot_sector=boot_sector,
        layout=layout,
        max_clusters=max_clusters,
    )