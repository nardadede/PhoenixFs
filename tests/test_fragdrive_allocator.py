import re
from dataclasses import replace

import pytest

from src.phoenixFs.fat32.fat import (
    Fat32EntryKind,
    classify_fat32_entry,
    read_fat32_cluster_chain,
    read_fat32_entry,
)
from src.phoenixFs.fragdrive.allocator import (
    allocate_fat32_cluster_chain,
    write_fat32_entry,
)
from src.phoenixFs.fragdrive.geometry import (
    Fat32ImageGeometry,
    calculate_fat32_image_geometry,
)
from src.phoenixFs.fragdrive.image_builder import (
    build_initial_fat32_table,
)


def _exact_error(message: str) -> str:
    return rf"\A{re.escape(message)}\Z"


def _replace_boot_sector(
    geometry: Fat32ImageGeometry,
    **changes: object,
) -> Fat32ImageGeometry:
    return replace(
        geometry,
        boot_sector=replace(geometry.boot_sector, **changes),
    )


def _replace_layout(
    geometry: Fat32ImageGeometry,
    **changes: object,
) -> Fat32ImageGeometry:
    return replace(
        geometry,
        layout=replace(geometry.layout, **changes),
    )


def _initial_mutable_table(
    geometry: Fat32ImageGeometry,
) -> bytearray:
    return bytearray(build_initial_fat32_table(geometry))


def _disk_with_first_fat(
    fat_table: bytearray,
    geometry: Fat32ImageGeometry,
) -> bytes:
    disk_data = bytearray(
        geometry.layout.fat_start_byte_offset + len(fat_table)
    )
    fat_start = geometry.layout.fat_start_byte_offset
    disk_data[fat_start:] = fat_table
    return bytes(disk_data)


def test_write_fat32_entry_returns_none_and_changes_only_target_entry():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    before = bytes(fat_table)
    cluster_number = 3
    entry_offset = cluster_number * 4

    result = write_fat32_entry(
        fat_table=fat_table,
        geometry=geometry,
        cluster_number=cluster_number,
        entry_value=0x00123456,
    )

    assert result is None
    assert fat_table[entry_offset : entry_offset + 4] == (
        b"\x56\x34\x12\x00"
    )
    assert fat_table[:entry_offset] == before[:entry_offset]
    assert fat_table[entry_offset + 4 :] == before[entry_offset + 4 :]


@pytest.mark.parametrize(
    ("entry_value", "expected_kind"),
    [
        (0x00000000, Fat32EntryKind.FREE),
        (0x00000007, Fat32EntryKind.NEXT_CLUSTER),
        (0x0FFFFFFF, Fat32EntryKind.END_OF_CHAIN),
    ],
)
def test_write_fat32_entry_writes_free_next_and_eoc_values(
    entry_value,
    expected_kind,
):
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)

    write_fat32_entry(
        fat_table=fat_table,
        geometry=geometry,
        cluster_number=3,
        entry_value=entry_value,
    )
    disk_data = _disk_with_first_fat(fat_table, geometry)
    stored_value = read_fat32_entry(
        disk_data=disk_data,
        layout=geometry.layout,
        cluster_number=3,
    )

    assert stored_value == entry_value
    assert classify_fat32_entry(stored_value) is expected_kind


@pytest.mark.parametrize("use_last_cluster", [False, True])
def test_write_fat32_entry_accepts_first_and_last_data_cluster(
    use_last_cluster,
):
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    cluster_number = (
        geometry.layout.data_cluster_count + 1
        if use_last_cluster
        else 2
    )

    write_fat32_entry(
        fat_table=fat_table,
        geometry=geometry,
        cluster_number=cluster_number,
        entry_value=0x0FFFFFFF,
    )

    entry_offset = cluster_number * 4
    assert fat_table[entry_offset : entry_offset + 4] == (
        b"\xFF\xFF\xFF\x0F"
    )


def test_write_fat32_entry_preserves_existing_reserved_high_nibble():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    cluster_number = 3
    entry_offset = cluster_number * 4
    fat_table[entry_offset : entry_offset + 4] = (
        0xA7654321
    ).to_bytes(4, byteorder="little")
    before = bytes(fat_table)

    write_fat32_entry(
        fat_table=fat_table,
        geometry=geometry,
        cluster_number=cluster_number,
        entry_value=5,
    )

    assert int.from_bytes(
        fat_table[entry_offset : entry_offset + 4],
        byteorder="little",
    ) == 0xA0000005
    assert fat_table[:entry_offset] == before[:entry_offset]
    assert fat_table[entry_offset + 4 :] == before[entry_offset + 4 :]
    assert read_fat32_entry(
        disk_data=_disk_with_first_fat(fat_table, geometry),
        layout=geometry.layout,
        cluster_number=cluster_number,
    ) == 5


def test_write_fat32_entry_builds_chain_readable_by_existing_fat_reader():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)

    write_fat32_entry(fat_table, geometry, 3, 7)
    write_fat32_entry(fat_table, geometry, 7, 9)
    write_fat32_entry(fat_table, geometry, 9, 0x0FFFFFFF)
    disk_data = _disk_with_first_fat(fat_table, geometry)

    assert read_fat32_entry(disk_data, geometry.layout, 3) == 7
    assert read_fat32_entry(disk_data, geometry.layout, 7) == 9
    assert read_fat32_entry(
        disk_data,
        geometry.layout,
        9,
    ) == 0x0FFFFFFF
    assert read_fat32_cluster_chain(
        disk_data=disk_data,
        layout=geometry.layout,
        first_cluster=3,
    ) == (3, 7, 9)


@pytest.mark.parametrize(
    "invalid_table",
    [b"", bytes(16), memoryview(bytearray(16)), []],
)
def test_write_fat32_entry_rejects_non_bytearray_table(invalid_table):
    geometry = calculate_fat32_image_geometry()
    before = bytes(invalid_table)

    with pytest.raises(
        TypeError,
        match=_exact_error("FAT32 table must be a bytearray."),
    ):
        write_fat32_entry(
            fat_table=invalid_table,
            geometry=geometry,
            cluster_number=3,
            entry_value=4,
        )

    assert bytes(invalid_table) == before


@pytest.mark.parametrize("bytes_per_sector", [0, 256, 8_192])
def test_write_fat32_entry_rejects_invalid_bytes_per_sector_without_mutation(
    bytes_per_sector,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        bytes_per_sector=bytes_per_sector,
    )
    fat_table = bytearray(b"unchanged")
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error("Invalid bytes per sector."),
    ):
        write_fat32_entry(fat_table, geometry, 3, 4)

    assert bytes(fat_table) == before


@pytest.mark.parametrize("sectors_per_fat", [0, -1])
def test_write_fat32_entry_rejects_nonpositive_sectors_per_fat_without_mutation(
    sectors_per_fat,
):
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        sectors_per_fat=sectors_per_fat,
    )
    fat_table = bytearray(b"unchanged")
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 sectors per FAT must be positive."),
    ):
        write_fat32_entry(fat_table, geometry, 3, 4)

    assert bytes(fat_table) == before


@pytest.mark.parametrize("data_cluster_count", [0, -1])
def test_write_fat32_entry_rejects_nonpositive_data_count_without_mutation(
    data_cluster_count,
):
    geometry = _replace_layout(
        calculate_fat32_image_geometry(),
        data_cluster_count=data_cluster_count,
    )
    fat_table = bytearray(b"unchanged")
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 data cluster count must be positive."
        ),
    ):
        write_fat32_entry(fat_table, geometry, 3, 4)

    assert bytes(fat_table) == before


def test_write_fat32_entry_rejects_insufficient_capacity_without_mutation():
    geometry = _replace_boot_sector(
        calculate_fat32_image_geometry(),
        sectors_per_fat=1,
    )
    fat_table = bytearray(geometry.boot_sector.bytes_per_sector)
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 table is too small for the data cluster count."
        ),
    ):
        write_fat32_entry(fat_table, geometry, 3, 4)

    assert bytes(fat_table) == before


@pytest.mark.parametrize("size_delta", [-1, 1])
def test_write_fat32_entry_rejects_wrong_table_size_without_mutation(
    size_delta,
):
    geometry = calculate_fat32_image_geometry()
    expected_size = (
        geometry.boot_sector.sectors_per_fat
        * geometry.boot_sector.bytes_per_sector
    )
    fat_table = bytearray(expected_size + size_delta)
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 table size does not match the image geometry."
        ),
    ):
        write_fat32_entry(fat_table, geometry, 3, 4)

    assert bytes(fat_table) == before


@pytest.mark.parametrize("cluster_number", [-1, 0, 1])
def test_write_fat32_entry_rejects_cluster_below_two_without_mutation(
    cluster_number,
):
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 cluster number must be at least 2."),
    ):
        write_fat32_entry(fat_table, geometry, cluster_number, 4)

    assert bytes(fat_table) == before


def test_write_fat32_entry_rejects_cluster_after_data_region_without_mutation():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    before = bytes(fat_table)
    cluster_number = geometry.layout.data_cluster_count + 2

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 cluster number exceeds the data region."
        ),
    ):
        write_fat32_entry(fat_table, geometry, cluster_number, 4)

    assert bytes(fat_table) == before


@pytest.mark.parametrize("entry_value", [-1, 0x10000000])
def test_write_fat32_entry_rejects_value_outside_28_bits_without_mutation(
    entry_value,
):
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 entry value must fit within 28 bits."
        ),
    ):
        write_fat32_entry(fat_table, geometry, 3, entry_value)

    assert bytes(fat_table) == before


def test_allocate_fat32_cluster_chain_links_clusters_and_changes_nothing_else():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    original_table = fat_table
    before = bytes(fat_table)
    expected = bytearray(before)
    expected[3 * 4 : 3 * 4 + 4] = (7).to_bytes(4, byteorder="little")
    expected[7 * 4 : 7 * 4 + 4] = (9).to_bytes(4, byteorder="little")
    expected[9 * 4 : 9 * 4 + 4] = (0x0FFFFFFF).to_bytes(
        4,
        byteorder="little",
    )

    result = allocate_fat32_cluster_chain(
        fat_table=fat_table,
        geometry=geometry,
        cluster_order=(3, 7, 9),
    )

    assert result is None
    assert fat_table is original_table
    assert fat_table == expected
    disk_data = _disk_with_first_fat(fat_table, geometry)
    assert read_fat32_entry(disk_data, geometry.layout, 3) == 7
    assert read_fat32_entry(disk_data, geometry.layout, 7) == 9
    assert read_fat32_entry(
        disk_data,
        geometry.layout,
        9,
    ) == 0x0FFFFFFF
    assert read_fat32_cluster_chain(
        disk_data=disk_data,
        layout=geometry.layout,
        first_cluster=3,
    ) == (3, 7, 9)


def test_allocate_fat32_cluster_chain_supports_one_cluster():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    before = bytes(fat_table)
    entry_offset = 5 * 4

    allocate_fat32_cluster_chain(
        fat_table=fat_table,
        geometry=geometry,
        cluster_order=(5,),
    )

    assert int.from_bytes(
        fat_table[entry_offset : entry_offset + 4],
        byteorder="little",
    ) == 0x0FFFFFFF
    assert fat_table[:entry_offset] == before[:entry_offset]
    assert fat_table[entry_offset + 4 :] == before[entry_offset + 4 :]
    assert read_fat32_cluster_chain(
        disk_data=_disk_with_first_fat(fat_table, geometry),
        layout=geometry.layout,
        first_cluster=5,
    ) == (5,)


def test_allocate_fat32_cluster_chain_preserves_each_reserved_high_nibble():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    fat_table[3 * 4 : 3 * 4 + 4] = (0xA0000000).to_bytes(
        4,
        byteorder="little",
    )
    fat_table[7 * 4 : 7 * 4 + 4] = (0xB0000000).to_bytes(
        4,
        byteorder="little",
    )
    fat_table[9 * 4 : 9 * 4 + 4] = (0xC0000000).to_bytes(
        4,
        byteorder="little",
    )

    allocate_fat32_cluster_chain(fat_table, geometry, (3, 7, 9))

    assert int.from_bytes(
        fat_table[3 * 4 : 3 * 4 + 4],
        byteorder="little",
    ) == 0xA0000007
    assert int.from_bytes(
        fat_table[7 * 4 : 7 * 4 + 4],
        byteorder="little",
    ) == 0xB0000009
    assert int.from_bytes(
        fat_table[9 * 4 : 9 * 4 + 4],
        byteorder="little",
    ) == 0xCFFFFFFF


@pytest.mark.parametrize(
    "invalid_table",
    [b"", bytes(16), memoryview(bytearray(16)), []],
)
def test_allocate_fat32_cluster_chain_rejects_non_bytearray_without_mutation(
    invalid_table,
):
    geometry = calculate_fat32_image_geometry()
    before = bytes(invalid_table)

    with pytest.raises(
        TypeError,
        match=_exact_error("FAT32 table must be a bytearray."),
    ):
        allocate_fat32_cluster_chain(invalid_table, geometry, (3, 7))

    assert bytes(invalid_table) == before


@pytest.mark.parametrize("size_delta", [-1, 1])
def test_allocate_fat32_cluster_chain_rejects_wrong_table_size_without_mutation(
    size_delta,
):
    geometry = calculate_fat32_image_geometry()
    expected_size = (
        geometry.boot_sector.sectors_per_fat
        * geometry.boot_sector.bytes_per_sector
    )
    fat_table = bytearray(expected_size + size_delta)
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 table size does not match the image geometry."
        ),
    ):
        allocate_fat32_cluster_chain(fat_table, geometry, (3, 7))

    assert bytes(fat_table) == before


def test_allocate_fat32_cluster_chain_rejects_empty_order_without_mutation():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 cluster chain must not be empty."),
    ):
        allocate_fat32_cluster_chain(fat_table, geometry, ())

    assert bytes(fat_table) == before


@pytest.mark.parametrize("cluster_number", [-1, 0, 1])
def test_allocate_fat32_cluster_chain_rejects_low_cluster_without_mutation(
    cluster_number,
):
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 cluster number must be at least 2."),
    ):
        allocate_fat32_cluster_chain(
            fat_table,
            geometry,
            (3, 7, cluster_number),
        )

    assert bytes(fat_table) == before


def test_allocate_fat32_cluster_chain_rejects_high_cluster_without_mutation():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    before = bytes(fat_table)
    invalid_cluster = geometry.layout.data_cluster_count + 2

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 cluster number exceeds the data region."
        ),
    ):
        allocate_fat32_cluster_chain(
            fat_table,
            geometry,
            (3, 7, invalid_cluster),
        )

    assert bytes(fat_table) == before


def test_allocate_fat32_cluster_chain_rejects_duplicates_without_mutation():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 cluster chain must not contain duplicate clusters."
        ),
    ):
        allocate_fat32_cluster_chain(fat_table, geometry, (3, 7, 3))

    assert bytes(fat_table) == before


def test_allocate_fat32_cluster_chain_rejects_root_cluster_without_mutation():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 cluster chain must not include the root directory cluster."
        ),
    ):
        allocate_fat32_cluster_chain(
            fat_table,
            geometry,
            (3, 7, geometry.boot_sector.root_directory_cluster),
        )

    assert bytes(fat_table) == before


def test_allocate_fat32_cluster_chain_rejects_allocated_cluster_without_mutation():
    geometry = calculate_fat32_image_geometry()
    fat_table = _initial_mutable_table(geometry)
    allocated_cluster_offset = 7 * 4
    fat_table[
        allocated_cluster_offset : allocated_cluster_offset + 4
    ] = (0xA0000005).to_bytes(4, byteorder="little")
    before = bytes(fat_table)

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 cluster chain contains an allocated cluster."
        ),
    ):
        allocate_fat32_cluster_chain(fat_table, geometry, (3, 7, 9))

    assert bytes(fat_table) == before
