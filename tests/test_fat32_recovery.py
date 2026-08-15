from dataclasses import FrozenInstanceError

import pytest

from src.phoenixFs.blockarena.builder import pad_block
from src.phoenixFs.blockarena.fragmenter import split_into_blocks
from src.phoenixFs.fat32.boot_sector import Fat32BootSector
from src.phoenixFs.fat32.directory import Fat32DirectoryEntry
from src.phoenixFs.fat32.layout import Fat32Layout
from src.phoenixFs.fat32.unallocated import Fat32ClusterCandidate
from src.phoenixFs.jpeg.parser import parse_baseline_jpeg
from src.phoenixFs.partition.mbr import (
    MbrPartitionEntry,
    parse_mbr_partition_table,
)
from src.phoenixFs.recovery import fat32 as fat32_recovery
from src.phoenixFs.recovery.fat32 import (
    Fat32JpegRecoveryCandidate,
    iter_deleted_fat32_jpeg_candidates,
    iter_deleted_jpeg_candidates_in_directory_data,
    iter_deleted_jpeg_candidates_in_fat32_partition,
    iter_deleted_jpeg_candidates_in_root_directory,
)
from tests.jpeg_samples import REAL_BASELINE_JPEG


def _build_layout(
    *,
    cluster_size_bytes: int = 256,
    data_cluster_count: int = 5,
) -> Fat32Layout:
    return Fat32Layout(
        volume_start_byte_offset=0,
        fat_start_byte_offset=0,
        data_start_byte_offset=64,
        cluster_size_bytes=cluster_size_bytes,
        data_cluster_count=data_cluster_count,
    )


def _build_boot_sector(
    *,
    root_directory_cluster: int = 2,
) -> Fat32BootSector:
    return Fat32BootSector(
        bytes_per_sector=512,
        sectors_per_cluster=1,
        reserved_sector_count=32,
        fat_count=2,
        total_sectors=100_000,
        sectors_per_fat=1_000,
        root_directory_cluster=root_directory_cluster,
    )


def _build_disk(
    layout: Fat32Layout,
    *,
    fat_entries: dict[int, int] | None = None,
    cluster_data: dict[int, bytes] | None = None,
) -> bytes:
    disk_data = bytearray(
        layout.data_start_byte_offset
        + layout.data_cluster_count * layout.cluster_size_bytes
    )

    for cluster_number, entry_value in (fat_entries or {}).items():
        entry_offset = layout.fat_start_byte_offset + cluster_number * 4
        disk_data[entry_offset : entry_offset + 4] = entry_value.to_bytes(
            4,
            byteorder="little",
        )

    for cluster_number, data in (cluster_data or {}).items():
        if len(data) != layout.cluster_size_bytes:
            raise ValueError("Test data must fill exactly one cluster.")
        cluster_offset = (
            layout.data_start_byte_offset
            + (cluster_number - 2) * layout.cluster_size_bytes
        )
        disk_data[
            cluster_offset : cluster_offset + layout.cluster_size_bytes
        ] = data

    return bytes(disk_data)


def _cluster_bytes(data: bytes, cluster_size: int) -> bytes:
    if len(data) > cluster_size:
        raise ValueError("Test data exceeds one cluster.")
    return data + bytes(cluster_size - len(data))


def _deleted_jpeg_entry(
    *,
    first_cluster: int = 2,
    file_size: int = len(REAL_BASELINE_JPEG),
    deleted: bool = True,
    extension: bytes = b"JPG",
) -> Fat32DirectoryEntry:
    return Fat32DirectoryEntry(
        raw_short_name=b"\xE5HOTO   " + extension,
        attributes=0x20,
        first_cluster=first_cluster,
        file_size=file_size,
        deleted=deleted,
    )


def _build_short_directory_entry(
    *,
    raw_short_name: bytes = b"\xE5HOTO   JPG",
    attributes: int = 0x20,
    first_cluster: int = 2,
    file_size: int = len(REAL_BASELINE_JPEG),
) -> bytes:
    if len(raw_short_name) != 11:
        raise ValueError("Test short name must contain exactly 11 bytes.")

    entry_data = bytearray(32)
    entry_data[0:11] = raw_short_name
    entry_data[11] = attributes
    entry_data[20:22] = (first_cluster >> 16).to_bytes(
        2,
        byteorder="little",
    )
    entry_data[26:28] = (first_cluster & 0xFFFF).to_bytes(
        2,
        byteorder="little",
    )
    entry_data[28:32] = file_size.to_bytes(4, byteorder="little")
    return bytes(entry_data)


def _build_fat32_boot_sector_bytes(
    *,
    bytes_per_sector: int = 512,
    sectors_per_cluster: int = 1,
    reserved_sector_count: int = 1,
    fat_count: int = 1,
    total_sectors: int = 66_038,
    sectors_per_fat: int = 512,
    root_directory_cluster: int = 3,
) -> bytes:
    boot_data = bytearray(512)
    boot_data[11:13] = bytes_per_sector.to_bytes(2, byteorder="little")
    boot_data[13] = sectors_per_cluster
    boot_data[14:16] = reserved_sector_count.to_bytes(2, byteorder="little")
    boot_data[16] = fat_count
    boot_data[17:19] = (0).to_bytes(2, byteorder="little")
    boot_data[19:21] = (0).to_bytes(2, byteorder="little")
    boot_data[22:24] = (0).to_bytes(2, byteorder="little")
    boot_data[32:36] = total_sectors.to_bytes(4, byteorder="little")
    boot_data[36:40] = sectors_per_fat.to_bytes(4, byteorder="little")
    boot_data[42:44] = (0).to_bytes(2, byteorder="little")
    boot_data[44:48] = root_directory_cluster.to_bytes(4, byteorder="little")
    boot_data[510:512] = b"\x55\xAA"
    return bytes(boot_data)


@pytest.fixture(scope="module")
def valid_fat32_partition_image():
    logical_sector_size = 4096
    partition_start_lba = 3
    partition_start = partition_start_lba * logical_sector_size
    boot_bytes = _build_fat32_boot_sector_bytes()
    volume_sector_count = 66_038
    volume_size = volume_sector_count * 512
    partition_sector_count = (
        volume_size + logical_sector_size - 1
    ) // logical_sector_size
    partition_end = (
        partition_start + partition_sector_count * logical_sector_size
    )
    disk_data = bytearray(partition_end)

    mbr_entry_offset = 446
    disk_data[mbr_entry_offset] = 0x80
    disk_data[mbr_entry_offset + 4] = 0x0C
    disk_data[mbr_entry_offset + 8 : mbr_entry_offset + 12] = (
        partition_start_lba.to_bytes(4, byteorder="little")
    )
    disk_data[mbr_entry_offset + 12 : mbr_entry_offset + 16] = (
        partition_sector_count.to_bytes(4, byteorder="little")
    )
    disk_data[510:512] = b"\x55\xAA"
    disk_data[partition_start : partition_start + 512] = boot_bytes

    fat_start = partition_start + 512
    root_fat_entry_offset = fat_start + 3 * 4
    disk_data[root_fat_entry_offset : root_fat_entry_offset + 4] = (
        0x0FFFFFF8
    ).to_bytes(4, byteorder="little")

    data_start = partition_start + 513 * 512
    jpeg_first_cluster_offset = data_start
    root_directory_offset = data_start + 512
    jpeg_second_cluster_offset = data_start + 2 * 512
    disk_data[
        jpeg_first_cluster_offset : jpeg_first_cluster_offset + 512
    ] = REAL_BASELINE_JPEG[:512]
    disk_data[
        jpeg_second_cluster_offset : jpeg_second_cluster_offset + 512
    ] = _cluster_bytes(REAL_BASELINE_JPEG[512:], 512)
    disk_data[
        root_directory_offset : root_directory_offset + 512
    ] = _cluster_bytes(
        _build_short_directory_entry(
            first_cluster=2,
            file_size=len(REAL_BASELINE_JPEG),
        ),
        512,
    )

    partition_entry = parse_mbr_partition_table(disk_data[:512])[0]
    return (
        disk_data,
        partition_entry,
        logical_sector_size,
        root_directory_offset,
    )


def _build_fragmented_jpeg_case():
    layout = _build_layout()
    jpeg_blocks = split_into_blocks(
        REAL_BASELINE_JPEG,
        layout.cluster_size_bytes,
    )
    cluster_candidates = (
        Fat32ClusterCandidate(cluster_number=2, data=jpeg_blocks[1]),
        Fat32ClusterCandidate(cluster_number=4, data=jpeg_blocks[0]),
        Fat32ClusterCandidate(
            cluster_number=6,
            data=pad_block(jpeg_blocks[2], layout.cluster_size_bytes),
        ),
    )
    entry = _deleted_jpeg_entry(first_cluster=4)
    return layout, cluster_candidates, entry


def test_iter_deleted_fat32_jpeg_candidates_maps_slots_to_cluster_numbers():
    layout, cluster_candidates, entry = _build_fragmented_jpeg_case()

    results = tuple(
        iter_deleted_fat32_jpeg_candidates(
            cluster_candidates=cluster_candidates,
            layout=layout,
            entry=entry,
            max_clusters=3,
        )
    )

    assert len(results) == 1
    candidate = results[0]
    assert candidate.directory_entry is entry
    assert candidate.cluster_order == (4, 2, 6)
    assert candidate.jpeg_bytes == REAL_BASELINE_JPEG
    assert candidate.jpeg_info == parse_baseline_jpeg(REAL_BASELINE_JPEG, 0)


def test_fat32_jpeg_recovery_candidate_is_immutable():
    layout, cluster_candidates, entry = _build_fragmented_jpeg_case()
    candidate = next(
        iter_deleted_fat32_jpeg_candidates(
            cluster_candidates=cluster_candidates,
            layout=layout,
            entry=entry,
            max_clusters=3,
        )
    )

    assert isinstance(candidate, Fat32JpegRecoveryCandidate)
    with pytest.raises(FrozenInstanceError):
        candidate.cluster_order = (4,)


@pytest.mark.parametrize("max_clusters", [0, -1])
def test_iter_deleted_fat32_jpeg_candidates_rejects_nonpositive_limit_lazily(
    max_clusters,
):
    iterator = iter_deleted_fat32_jpeg_candidates(
        cluster_candidates=(),
        layout=_build_layout(),
        entry=_deleted_jpeg_entry(),
        max_clusters=max_clusters,
    )

    assert iter(iterator) is iterator
    with pytest.raises(ValueError, match="Maximum cluster count must be positive"):
        next(iterator)


def test_iter_deleted_fat32_jpeg_candidates_rejects_zero_cluster_size():
    layout = _build_layout(cluster_size_bytes=0)

    with pytest.raises(ValueError, match="FAT32 cluster size must be positive"):
        tuple(
            iter_deleted_fat32_jpeg_candidates(
                cluster_candidates=(),
                layout=layout,
                entry=_deleted_jpeg_entry(),
                max_clusters=1,
            )
        )


@pytest.mark.parametrize(
    "entry",
    [
        _deleted_jpeg_entry(deleted=False),
        _deleted_jpeg_entry(extension=b"PNG"),
    ],
    ids=["not-deleted", "not-jpg"],
)
def test_iter_deleted_fat32_jpeg_candidates_rejects_invalid_entry(entry):
    with pytest.raises(ValueError, match="Entry must be a deleted JPEG candidate"):
        tuple(
            iter_deleted_fat32_jpeg_candidates(
                cluster_candidates=(),
                layout=_build_layout(),
                entry=entry,
                max_clusters=3,
            )
        )


def test_iter_deleted_fat32_jpeg_candidates_rejects_first_cluster_outside_data():
    layout = _build_layout(data_cluster_count=1)
    entry = _deleted_jpeg_entry(first_cluster=3)

    with pytest.raises(ValueError, match="first cluster is outside the data region"):
        tuple(
            iter_deleted_fat32_jpeg_candidates(
                cluster_candidates=(),
                layout=layout,
                entry=entry,
                max_clusters=1,
            )
        )


def test_iter_deleted_fat32_jpeg_candidates_returns_empty_when_limit_is_too_small():
    entry = _deleted_jpeg_entry(file_size=513)

    assert tuple(
        iter_deleted_fat32_jpeg_candidates(
            cluster_candidates=(),
            layout=_build_layout(),
            entry=entry,
            max_clusters=2,
        )
    ) == ()


def test_iter_deleted_fat32_jpeg_candidates_requires_first_cluster_in_pool():
    layout = _build_layout(cluster_size_bytes=768, data_cluster_count=1)

    assert tuple(
        iter_deleted_fat32_jpeg_candidates(
            cluster_candidates=(),
            layout=layout,
            entry=_deleted_jpeg_entry(first_cluster=2),
            max_clusters=1,
        )
    ) == ()


def test_iter_deleted_fat32_jpeg_candidates_rejects_wrong_first_cluster():
    layout = _build_layout(cluster_size_bytes=768, data_cluster_count=2)
    cluster_candidates = (
        Fat32ClusterCandidate(
            cluster_number=2,
            data=_cluster_bytes(b"NOT THE JPEG", layout.cluster_size_bytes),
        ),
        Fat32ClusterCandidate(
            cluster_number=3,
            data=_cluster_bytes(REAL_BASELINE_JPEG, layout.cluster_size_bytes),
        ),
    )

    assert tuple(
        iter_deleted_fat32_jpeg_candidates(
            cluster_candidates=cluster_candidates,
            layout=layout,
            entry=_deleted_jpeg_entry(first_cluster=2),
            max_clusters=1,
        )
    ) == ()


def test_iter_deleted_fat32_jpeg_candidates_rejects_nonzero_soi_offset():
    layout = _build_layout(cluster_size_bytes=768, data_cluster_count=1)
    cluster_candidates = (
        Fat32ClusterCandidate(
            cluster_number=2,
            data=_cluster_bytes(
                b"JUNK" + REAL_BASELINE_JPEG,
                layout.cluster_size_bytes,
            ),
        ),
    )

    assert tuple(
        iter_deleted_fat32_jpeg_candidates(
            cluster_candidates=cluster_candidates,
            layout=layout,
            entry=_deleted_jpeg_entry(first_cluster=2),
            max_clusters=1,
        )
    ) == ()


def test_iter_deleted_fat32_jpeg_candidates_rejects_file_size_mismatch():
    layout = _build_layout(cluster_size_bytes=768, data_cluster_count=1)
    cluster_candidates = (
        Fat32ClusterCandidate(
            cluster_number=2,
            data=_cluster_bytes(REAL_BASELINE_JPEG, layout.cluster_size_bytes),
        ),
    )

    assert tuple(
        iter_deleted_fat32_jpeg_candidates(
            cluster_candidates=cluster_candidates,
            layout=layout,
            entry=_deleted_jpeg_entry(
                first_cluster=2,
                file_size=len(REAL_BASELINE_JPEG) + 1,
            ),
            max_clusters=1,
        )
    ) == ()


def test_iter_deleted_fat32_jpeg_candidates_recovers_single_cluster_jpeg():
    layout = _build_layout(cluster_size_bytes=768, data_cluster_count=1)
    entry = _deleted_jpeg_entry(first_cluster=2)
    cluster_candidates = (
        Fat32ClusterCandidate(
            cluster_number=2,
            data=_cluster_bytes(REAL_BASELINE_JPEG, layout.cluster_size_bytes),
        ),
    )

    results = tuple(
        iter_deleted_fat32_jpeg_candidates(
            cluster_candidates=cluster_candidates,
            layout=layout,
            entry=entry,
            max_clusters=1,
        )
    )

    assert len(results) == 1
    assert results[0].cluster_order == (2,)
    assert results[0].jpeg_bytes == REAL_BASELINE_JPEG
    assert results[0].directory_entry is entry


def test_directory_jpeg_candidates_propagates_fat_error_lazily():
    layout = Fat32Layout(
        volume_start_byte_offset=0,
        fat_start_byte_offset=0,
        data_start_byte_offset=32,
        cluster_size_bytes=4,
        data_cluster_count=1,
    )
    iterator = iter_deleted_jpeg_candidates_in_directory_data(
        disk_data=bytes(11),
        layout=layout,
        directory_data=_build_short_directory_entry(
            first_cluster=2,
            file_size=4,
        ),
        max_clusters=1,
    )

    with pytest.raises(EOFError, match="FAT32 entry exceeds the disk image size"):
        next(iterator)


def test_directory_jpeg_candidates_delegates_to_recovery_for_one_entry():
    layout = _build_layout(cluster_size_bytes=768, data_cluster_count=1)
    disk_data = _build_disk(
        layout,
        cluster_data={
            2: _cluster_bytes(REAL_BASELINE_JPEG, layout.cluster_size_bytes),
        },
    )
    directory_data = _build_short_directory_entry()

    results = tuple(
        iter_deleted_jpeg_candidates_in_directory_data(
            disk_data=disk_data,
            layout=layout,
            directory_data=directory_data,
            max_clusters=1,
        )
    )

    assert len(results) == 1
    assert results[0].directory_entry.raw_short_name == b"\xE5HOTO   JPG"
    assert results[0].cluster_order == (2,)
    assert results[0].jpeg_bytes == REAL_BASELINE_JPEG
    assert results[0].jpeg_info == parse_baseline_jpeg(REAL_BASELINE_JPEG, 0)


def test_directory_jpeg_candidates_preserves_multiple_entry_order():
    layout = _build_layout(cluster_size_bytes=768, data_cluster_count=1)
    disk_data = _build_disk(
        layout,
        cluster_data={
            2: _cluster_bytes(REAL_BASELINE_JPEG, layout.cluster_size_bytes),
        },
    )
    first_name = b"\xE5IRST   JPG"
    second_name = b"\xE5ECOND  jpg"
    directory_data = b"".join(
        (
            _build_short_directory_entry(raw_short_name=first_name),
            _build_short_directory_entry(raw_short_name=second_name),
        )
    )

    results = tuple(
        iter_deleted_jpeg_candidates_in_directory_data(
            disk_data=disk_data,
            layout=layout,
            directory_data=directory_data,
            max_clusters=1,
        )
    )

    assert tuple(
        result.directory_entry.raw_short_name for result in results
    ) == (first_name, second_name)
    assert tuple(result.cluster_order for result in results) == ((2,), (2,))
    assert all(result.jpeg_bytes == REAL_BASELINE_JPEG for result in results)


def test_directory_jpeg_candidates_scans_free_clusters_once_for_multiple_entries(
    monkeypatch,
):
    layout = _build_layout(cluster_size_bytes=768, data_cluster_count=1)
    disk_data = b"disk image passed to scanner"
    cluster_candidate = Fat32ClusterCandidate(
        cluster_number=2,
        data=_cluster_bytes(REAL_BASELINE_JPEG, layout.cluster_size_bytes),
    )
    scan_calls = []

    def fake_cluster_scan(*, disk_data, layout):
        scan_calls.append((disk_data, layout))
        return iter((cluster_candidate,))

    monkeypatch.setattr(
        fat32_recovery,
        "iter_nonzero_free_fat32_clusters",
        fake_cluster_scan,
    )
    directory_data = b"".join(
        (
            _build_short_directory_entry(raw_short_name=b"\xE5IRST   JPG"),
            _build_short_directory_entry(raw_short_name=b"\xE5ECOND  JPG"),
        )
    )

    results = tuple(
        iter_deleted_jpeg_candidates_in_directory_data(
            disk_data=disk_data,
            layout=layout,
            directory_data=directory_data,
            max_clusters=1,
        )
    )

    assert scan_calls == [(disk_data, layout)]
    assert len(results) == 2


def test_directory_jpeg_candidates_does_not_scan_without_deleted_entries(
    monkeypatch,
):
    scan_calls = []

    def fake_cluster_scan(*, disk_data, layout):
        scan_calls.append((disk_data, layout))
        return iter(())

    monkeypatch.setattr(
        fat32_recovery,
        "iter_nonzero_free_fat32_clusters",
        fake_cluster_scan,
    )

    results = tuple(
        iter_deleted_jpeg_candidates_in_directory_data(
            disk_data=b"unused disk data",
            layout=_build_layout(),
            directory_data=_build_short_directory_entry(
                raw_short_name=b"ACTIVE  JPG",
            ),
            max_clusters=1,
        )
    )

    assert results == ()
    assert scan_calls == []


def test_directory_jpeg_candidates_filters_active_and_non_jpg_entries():
    layout = _build_layout(cluster_size_bytes=768, data_cluster_count=1)
    disk_data = _build_disk(
        layout,
        cluster_data={
            2: _cluster_bytes(REAL_BASELINE_JPEG, layout.cluster_size_bytes),
        },
    )
    matching_name = b"\xE5ATCH   JPG"
    directory_data = b"".join(
        (
            _build_short_directory_entry(raw_short_name=b"ACTIVE  JPG"),
            _build_short_directory_entry(raw_short_name=b"\xE5HOTO   PNG"),
            _build_short_directory_entry(raw_short_name=matching_name),
        )
    )

    results = tuple(
        iter_deleted_jpeg_candidates_in_directory_data(
            disk_data=disk_data,
            layout=layout,
            directory_data=directory_data,
            max_clusters=1,
        )
    )

    assert len(results) == 1
    assert results[0].directory_entry.raw_short_name == matching_name


@pytest.mark.parametrize(
    "directory_data",
    [
        b"",
        _build_short_directory_entry(raw_short_name=b"ACTIVE  JPG"),
        _build_short_directory_entry(raw_short_name=b"\xE5HOTO   PNG"),
    ],
    ids=["empty", "active-jpg", "deleted-non-jpg"],
)
def test_directory_jpeg_candidates_returns_empty_without_matches(directory_data):
    assert tuple(
        iter_deleted_jpeg_candidates_in_directory_data(
            disk_data=b"",
            layout=_build_layout(),
            directory_data=directory_data,
            max_clusters=1,
        )
    ) == ()


@pytest.mark.parametrize("max_clusters", [0, -1])
def test_directory_jpeg_candidates_rejects_nonpositive_limit_for_empty_directory(
    max_clusters,
):
    iterator = iter_deleted_jpeg_candidates_in_directory_data(
        disk_data=b"",
        layout=_build_layout(),
        directory_data=b"",
        max_clusters=max_clusters,
    )

    assert iter(iterator) is iterator
    with pytest.raises(ValueError, match="Maximum cluster count must be positive"):
        next(iterator)


def test_directory_jpeg_candidates_propagates_incomplete_directory_error():
    iterator = iter_deleted_jpeg_candidates_in_directory_data(
        disk_data=b"",
        layout=_build_layout(),
        directory_data=b"incomplete",
        max_clusters=1,
    )

    with pytest.raises(EOFError, match="directory data ends with an incomplete entry"):
        next(iterator)


def test_directory_jpeg_candidates_propagates_malformed_entry_error():
    malformed_entry = _build_short_directory_entry(first_cluster=1)

    with pytest.raises(ValueError, match="invalid first cluster"):
        tuple(
            iter_deleted_jpeg_candidates_in_directory_data(
                disk_data=b"",
                layout=_build_layout(),
                directory_data=malformed_entry,
                max_clusters=1,
            )
        )


def test_root_directory_candidates_uses_boot_sector_root_and_recovers_jpeg():
    layout = _build_layout(cluster_size_bytes=768, data_cluster_count=3)
    boot_sector = _build_boot_sector(root_directory_cluster=4)
    disk_data = _build_disk(
        layout,
        fat_entries={4: 0x0FFFFFF8},
        cluster_data={
            2: _cluster_bytes(REAL_BASELINE_JPEG, layout.cluster_size_bytes),
            4: _cluster_bytes(
                _build_short_directory_entry(first_cluster=2),
                layout.cluster_size_bytes,
            ),
        },
    )

    results = tuple(
        iter_deleted_jpeg_candidates_in_root_directory(
            disk_data=disk_data,
            boot_sector=boot_sector,
            layout=layout,
            max_clusters=1,
        )
    )

    assert len(results) == 1
    assert results[0].directory_entry.first_cluster == 2
    assert results[0].cluster_order == (2,)
    assert results[0].jpeg_bytes == REAL_BASELINE_JPEG
    assert results[0].jpeg_info == parse_baseline_jpeg(REAL_BASELINE_JPEG, 0)


def test_root_directory_candidates_follows_fragmented_root_chain():
    layout = _build_layout(cluster_size_bytes=256, data_cluster_count=5)
    boot_sector = _build_boot_sector(root_directory_cluster=3)
    jpeg_blocks = split_into_blocks(
        REAL_BASELINE_JPEG,
        layout.cluster_size_bytes,
    )
    first_root_cluster = b"".join(
        _build_short_directory_entry(
            raw_short_name=f"ACTIVE{index:02d}".encode() + b"TXT",
            first_cluster=0,
            file_size=0,
        )
        for index in range(8)
    )
    second_root_cluster = _cluster_bytes(
        _build_short_directory_entry(first_cluster=4),
        layout.cluster_size_bytes,
    )
    disk_data = _build_disk(
        layout,
        fat_entries={3: 5, 5: 0x0FFFFFF8},
        cluster_data={
            2: jpeg_blocks[1],
            3: first_root_cluster,
            4: jpeg_blocks[0],
            5: second_root_cluster,
            6: pad_block(jpeg_blocks[2], layout.cluster_size_bytes),
        },
    )

    results = tuple(
        iter_deleted_jpeg_candidates_in_root_directory(
            disk_data=disk_data,
            boot_sector=boot_sector,
            layout=layout,
            max_clusters=3,
        )
    )

    assert len(results) == 1
    assert results[0].cluster_order == (4, 2, 6)
    assert results[0].jpeg_bytes == REAL_BASELINE_JPEG


@pytest.mark.parametrize("max_clusters", [0, -1])
def test_root_directory_candidates_rejects_nonpositive_limit_lazily(
    max_clusters,
):
    iterator = iter_deleted_jpeg_candidates_in_root_directory(
        disk_data=b"",
        boot_sector=_build_boot_sector(),
        layout=_build_layout(),
        max_clusters=max_clusters,
    )

    assert iter(iterator) is iterator
    with pytest.raises(ValueError, match="Maximum cluster count must be positive"):
        next(iterator)


def test_root_directory_candidates_rejects_zero_cluster_size():
    with pytest.raises(ValueError, match="FAT32 cluster size must be positive"):
        tuple(
            iter_deleted_jpeg_candidates_in_root_directory(
                disk_data=b"",
                boot_sector=_build_boot_sector(),
                layout=_build_layout(cluster_size_bytes=0),
                max_clusters=1,
            )
        )


@pytest.mark.parametrize(
    ("root_cluster", "message"),
    [
        (1, "cluster number must be at least 2"),
        (3, "cluster number exceeds the data region"),
    ],
    ids=["below-data-range", "above-data-range"],
)
def test_root_directory_candidates_rejects_out_of_range_root_cluster(
    root_cluster,
    message,
):
    layout = _build_layout(cluster_size_bytes=64, data_cluster_count=1)

    with pytest.raises(ValueError, match=message):
        tuple(
            iter_deleted_jpeg_candidates_in_root_directory(
                disk_data=bytes(128),
                boot_sector=_build_boot_sector(
                    root_directory_cluster=root_cluster,
                ),
                layout=layout,
                max_clusters=1,
            )
        )


def test_root_directory_candidates_rejects_free_root_chain_entry():
    layout = _build_layout(cluster_size_bytes=64, data_cluster_count=1)
    disk_data = _build_disk(layout)

    with pytest.raises(ValueError, match="cluster chain reaches a free cluster"):
        tuple(
            iter_deleted_jpeg_candidates_in_root_directory(
                disk_data=disk_data,
                boot_sector=_build_boot_sector(root_directory_cluster=2),
                layout=layout,
                max_clusters=1,
            )
        )


def test_root_directory_candidates_propagates_truncated_fat_error():
    layout = Fat32Layout(
        volume_start_byte_offset=0,
        fat_start_byte_offset=0,
        data_start_byte_offset=32,
        cluster_size_bytes=32,
        data_cluster_count=1,
    )

    with pytest.raises(EOFError, match="FAT32 entry exceeds the disk image size"):
        tuple(
            iter_deleted_jpeg_candidates_in_root_directory(
                disk_data=bytes(11),
                boot_sector=_build_boot_sector(root_directory_cluster=2),
                layout=layout,
                max_clusters=1,
            )
        )


def test_root_directory_candidates_propagates_truncated_directory_cluster():
    layout = Fat32Layout(
        volume_start_byte_offset=0,
        fat_start_byte_offset=0,
        data_start_byte_offset=32,
        cluster_size_bytes=32,
        data_cluster_count=1,
    )
    disk_data = bytearray(63)
    disk_data[8:12] = (0x0FFFFFF8).to_bytes(4, byteorder="little")

    with pytest.raises(EOFError, match="cluster exceeds the disk image size"):
        tuple(
            iter_deleted_jpeg_candidates_in_root_directory(
                disk_data=bytes(disk_data),
                boot_sector=_build_boot_sector(root_directory_cluster=2),
                layout=layout,
                max_clusters=1,
            )
        )


def test_root_directory_candidates_returns_empty_without_deleted_entries():
    layout = _build_layout(cluster_size_bytes=64, data_cluster_count=1)
    disk_data = _build_disk(
        layout,
        fat_entries={2: 0x0FFFFFF8},
        cluster_data={
            2: _cluster_bytes(
                _build_short_directory_entry(
                    raw_short_name=b"ACTIVE  JPG",
                ),
                layout.cluster_size_bytes,
            ),
        },
    )

    assert tuple(
        iter_deleted_jpeg_candidates_in_root_directory(
            disk_data=disk_data,
            boot_sector=_build_boot_sector(root_directory_cluster=2),
            layout=layout,
            max_clusters=1,
        )
    ) == ()


def test_partition_candidates_recovers_from_nondefault_partition_offset(
    valid_fat32_partition_image,
):
    (
        disk_data,
        partition_entry,
        logical_sector_size,
        _,
    ) = valid_fat32_partition_image

    results = tuple(
        iter_deleted_jpeg_candidates_in_fat32_partition(
            disk_data=disk_data,
            partition_entry=partition_entry,
            max_clusters=2,
            logical_sector_size=logical_sector_size,
        )
    )

    assert partition_entry.start_lba == 3
    assert logical_sector_size == 4096
    assert len(results) == 1
    assert results[0].directory_entry.first_cluster == 2
    assert results[0].cluster_order == (2, 4)
    assert results[0].jpeg_bytes == REAL_BASELINE_JPEG
    assert results[0].jpeg_info == parse_baseline_jpeg(REAL_BASELINE_JPEG, 0)


@pytest.mark.parametrize("max_clusters", [0, -1])
def test_partition_candidates_rejects_nonpositive_limit_lazily(max_clusters):
    iterator = iter_deleted_jpeg_candidates_in_fat32_partition(
        disk_data=b"",
        partition_entry=MbrPartitionEntry(
            entry_index=0,
            bootable=False,
            partition_type=0x0C,
            start_lba=1,
            sector_count=1,
        ),
        max_clusters=max_clusters,
    )

    assert iter(iterator) is iterator
    with pytest.raises(ValueError, match="Maximum cluster count must be positive"):
        next(iterator)


def test_partition_candidates_rejects_non_fat32_partition_type():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x07,
        start_lba=1,
        sector_count=1,
    )

    with pytest.raises(ValueError, match="not supported as FAT32"):
        tuple(
            iter_deleted_jpeg_candidates_in_fat32_partition(
                disk_data=b"",
                partition_entry=entry,
                max_clusters=1,
            )
        )


@pytest.mark.parametrize("logical_sector_size", [0, -512])
def test_partition_candidates_rejects_invalid_logical_sector_size(
    logical_sector_size,
):
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=1,
        sector_count=1,
    )

    with pytest.raises(ValueError, match="Logical sector size must be positive"):
        tuple(
            iter_deleted_jpeg_candidates_in_fat32_partition(
                disk_data=b"",
                partition_entry=entry,
                max_clusters=1,
                logical_sector_size=logical_sector_size,
            )
        )


def test_partition_candidates_rejects_partition_outside_disk_image():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=2,
        sector_count=3,
    )

    with pytest.raises(EOFError, match="Partition exceeds the disk image size"):
        tuple(
            iter_deleted_jpeg_candidates_in_fat32_partition(
                disk_data=bytes(2048),
                partition_entry=entry,
                max_clusters=1,
            )
        )


def test_partition_candidates_rejects_boot_sector_truncated_by_partition():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=1,
        sector_count=1,
    )

    with pytest.raises(EOFError, match="boot sector exceeds the partition boundary"):
        tuple(
            iter_deleted_jpeg_candidates_in_fat32_partition(
                disk_data=bytes(512),
                partition_entry=entry,
                max_clusters=1,
                logical_sector_size=256,
            )
        )


def test_partition_candidates_rejects_volume_larger_than_partition():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0C,
        start_lba=1,
        sector_count=1,
    )
    disk_data = bytearray(1024)
    disk_data[512:1024] = _build_fat32_boot_sector_bytes(
        total_sectors=2,
        sectors_per_fat=1,
        root_directory_cluster=2,
    )

    with pytest.raises(ValueError, match="volume exceeds the MBR partition size"):
        tuple(
            iter_deleted_jpeg_candidates_in_fat32_partition(
                disk_data=bytes(disk_data),
                partition_entry=entry,
                max_clusters=1,
            )
        )


def test_partition_candidates_propagates_invalid_calculated_layout():
    entry = MbrPartitionEntry(
        entry_index=0,
        bootable=False,
        partition_type=0x0B,
        start_lba=1,
        sector_count=10,
    )
    disk_data = bytearray(11 * 512)
    disk_data[512:1024] = _build_fat32_boot_sector_bytes(
        total_sectors=10,
        sectors_per_fat=1,
        root_directory_cluster=2,
    )

    with pytest.raises(ValueError, match="not contain enough data clusters"):
        tuple(
            iter_deleted_jpeg_candidates_in_fat32_partition(
                disk_data=bytes(disk_data),
                partition_entry=entry,
                max_clusters=1,
            )
        )


def test_partition_candidates_returns_empty_without_deleted_entries(
    valid_fat32_partition_image,
):
    (
        disk_data,
        partition_entry,
        logical_sector_size,
        root_directory_offset,
    ) = valid_fat32_partition_image
    original_name = bytes(
        disk_data[root_directory_offset : root_directory_offset + 11]
    )
    disk_data[
        root_directory_offset : root_directory_offset + 11
    ] = b"ACTIVE  JPG"

    try:
        results = tuple(
            iter_deleted_jpeg_candidates_in_fat32_partition(
                disk_data=disk_data,
                partition_entry=partition_entry,
                max_clusters=2,
                logical_sector_size=logical_sector_size,
            )
        )
    finally:
        disk_data[
            root_directory_offset : root_directory_offset + 11
        ] = original_name

    assert results == ()
