import re
from dataclasses import replace

import pytest

from src.phoenixFs.fat32.directory import (
    Fat32DirectoryEntry,
    iter_fat32_short_directory_entries,
    parse_fat32_short_directory_entry,
)
from src.phoenixFs.fragdrive.directory_builder import (
    build_fat32_root_directory_cluster,
    build_fat32_short_file_entry,
)
from src.phoenixFs.fragdrive.geometry import (
    calculate_fat32_image_geometry,
)


def _exact_error(message: str) -> str:
    return rf"\A{re.escape(message)}\Z"


def test_build_fat32_short_file_entry_writes_exact_32_byte_layout():
    geometry = calculate_fat32_image_geometry()

    entry = build_fat32_short_file_entry(
        geometry=geometry,
        raw_short_name=b"PHOTO   JPG",
        first_cluster=0x00010006,
        file_size=0x12345678,
    )

    assert entry == (
        b"PHOTO   JPG"
        b"\x20"
        b"\x00\x00"
        b"\x00\x00"
        b"\x21\x00"
        b"\x21\x00"
        b"\x01\x00"
        b"\x00\x00"
        b"\x21\x00"
        b"\x06\x00"
        b"\x78\x56\x34\x12"
    )
    assert len(entry) == 32


def test_build_fat32_short_file_entry_round_trips_through_directory_parser():
    geometry = calculate_fat32_image_geometry()

    entry_data = build_fat32_short_file_entry(
        geometry=geometry,
        raw_short_name=b"PHOENIX JPG",
        first_cluster=65_542,
        file_size=91_337,
        attributes=0x23,
    )

    assert parse_fat32_short_directory_entry(entry_data) == (
        Fat32DirectoryEntry(
            raw_short_name=b"PHOENIX JPG",
            attributes=0x23,
            first_cluster=65_542,
            file_size=91_337,
            deleted=False,
        )
    )


def test_build_fat32_short_file_entry_returns_immutable_bytes():
    entry = build_fat32_short_file_entry(
        geometry=calculate_fat32_image_geometry(),
        raw_short_name=b"PHOTO   JPG",
        first_cluster=3,
        file_size=1,
    )

    assert type(entry) is bytes


def test_build_fat32_short_file_entry_uses_deterministic_fat_epoch_fields():
    entry = build_fat32_short_file_entry(
        geometry=calculate_fat32_image_geometry(),
        raw_short_name=b"PHOTO   JPG",
        first_cluster=3,
        file_size=1,
    )

    assert entry[12] == 0
    assert entry[13] == 0
    assert int.from_bytes(entry[14:16], byteorder="little") == 0
    assert int.from_bytes(entry[16:18], byteorder="little") == 0x0021
    assert int.from_bytes(entry[18:20], byteorder="little") == 0x0021
    assert int.from_bytes(entry[22:24], byteorder="little") == 0
    assert int.from_bytes(entry[24:26], byteorder="little") == 0x0021


def test_build_fat32_short_file_entry_splits_high_and_low_cluster_words():
    geometry = calculate_fat32_image_geometry()
    first_cluster = geometry.layout.data_cluster_count + 1

    entry = build_fat32_short_file_entry(
        geometry=geometry,
        raw_short_name=b"PHOTO   JPG",
        first_cluster=first_cluster,
        file_size=1,
    )

    assert first_cluster == 0x00010006
    assert entry[20:22] == b"\x01\x00"
    assert entry[26:28] == b"\x06\x00"
    assert parse_fat32_short_directory_entry(entry).first_cluster == (
        first_cluster
    )


@pytest.mark.parametrize(
    "attributes",
    [
        0x00,
        0x01,
        0x02,
        0x03,
        0x04,
        0x05,
        0x06,
        0x07,
        0x20,
        0x21,
        0x22,
        0x23,
        0x24,
        0x25,
        0x26,
        0x27,
    ],
)
def test_build_fat32_short_file_entry_accepts_regular_file_attributes(
    attributes,
):
    entry = build_fat32_short_file_entry(
        geometry=calculate_fat32_image_geometry(),
        raw_short_name=b"PHOTO   JPG",
        first_cluster=3,
        file_size=1,
        attributes=attributes,
    )

    assert entry[11] == attributes
    assert parse_fat32_short_directory_entry(entry).attributes == attributes


def test_build_fat32_short_file_entry_defaults_to_archive_attribute():
    entry = build_fat32_short_file_entry(
        geometry=calculate_fat32_image_geometry(),
        raw_short_name=b"PHOTO   JPG",
        first_cluster=3,
        file_size=1,
    )

    assert entry[11] == 0x20


@pytest.mark.parametrize(
    "raw_short_name",
    [
        b"A       JPG",
        b"ABCDEFGHJPG",
        b"PHOTO      ",
        b"A       J  ",
    ],
)
def test_build_fat32_short_file_entry_accepts_valid_padding_forms(
    raw_short_name,
):
    entry = build_fat32_short_file_entry(
        geometry=calculate_fat32_image_geometry(),
        raw_short_name=raw_short_name,
        first_cluster=3,
        file_size=1,
    )

    assert entry[0:11] == raw_short_name


@pytest.mark.parametrize(
    "allowed_character",
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789$%'-_@~`!(){}^#&",
)
def test_build_fat32_short_file_entry_accepts_supported_name_characters(
    allowed_character,
):
    raw_short_name = bytes((allowed_character,)) + b"       JPG"

    entry = build_fat32_short_file_entry(
        geometry=calculate_fat32_image_geometry(),
        raw_short_name=raw_short_name,
        first_cluster=3,
        file_size=1,
    )

    assert entry[0:11] == raw_short_name


@pytest.mark.parametrize(
    "invalid_name",
    [
        "PHOTO   JPG",
        bytearray(b"PHOTO   JPG"),
        memoryview(b"PHOTO   JPG"),
        None,
    ],
)
def test_build_fat32_short_file_entry_rejects_non_bytes_name(invalid_name):
    with pytest.raises(
        TypeError,
        match=_exact_error("FAT32 short name must be bytes."),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=invalid_name,
            first_cluster=3,
            file_size=1,
        )


@pytest.mark.parametrize(
    "invalid_name",
    [b"", b"PHOTO  JPG", b"PHOTO    JPG", b"PHOTO   JPEG"],
)
def test_build_fat32_short_file_entry_requires_exactly_11_name_bytes(
    invalid_name,
):
    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 short name must contain exactly 11 bytes."
        ),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=invalid_name,
            first_cluster=3,
            file_size=1,
        )


def test_build_fat32_short_file_entry_rejects_empty_base_name():
    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 short name base must not be empty."),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=b"        JPG",
            first_cluster=3,
            file_size=1,
        )


@pytest.mark.parametrize(
    "invalid_name",
    [
        b"PHO TO  JPG",
        b"P OTO   JPG",
        b"PHOTO   J G",
        b"PHOTO   J P",
    ],
)
def test_build_fat32_short_file_entry_rejects_non_trailing_padding(
    invalid_name,
):
    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 short name must use trailing spaces for padding."
        ),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=invalid_name,
            first_cluster=3,
            file_size=1,
        )


@pytest.mark.parametrize(
    "invalid_character",
    [b"a", b".", b"/", b"\\", b"+", b",", b";", b"=", b"[", b"]", b"\x00"],
)
def test_build_fat32_short_file_entry_rejects_unsupported_name_characters(
    invalid_character,
):
    invalid_name = invalid_character + b"       JPG"

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 short name contains unsupported characters."
        ),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=invalid_name,
            first_cluster=3,
            file_size=1,
        )


@pytest.mark.parametrize("attributes", [-1, 0x100, 0x1FF])
def test_build_fat32_short_file_entry_rejects_attribute_outside_byte(
    attributes,
):
    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 attributes must fit within one byte."),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=b"PHOTO   JPG",
            first_cluster=3,
            file_size=1,
            attributes=attributes,
        )


def test_build_fat32_short_file_entry_rejects_long_file_name_attributes():
    with pytest.raises(
        ValueError,
        match=_exact_error(
            "Long file name attributes cannot be used for a short file "
            "entry."
        ),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=b"PHOTO   JPG",
            first_cluster=3,
            file_size=1,
            attributes=0x0F,
        )


@pytest.mark.parametrize("attributes", [0x08, 0x10, 0x18, 0x28, 0x30])
def test_build_fat32_short_file_entry_rejects_directory_or_volume_attributes(
    attributes,
):
    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 short file entry cannot be a directory or volume label."
        ),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=b"PHOTO   JPG",
            first_cluster=3,
            file_size=1,
            attributes=attributes,
        )


@pytest.mark.parametrize("attributes", [0x40, 0x80, 0xC0])
def test_build_fat32_short_file_entry_rejects_reserved_attribute_bits(
    attributes,
):
    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 short file attributes contain reserved bits."
        ),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=b"PHOTO   JPG",
            first_cluster=3,
            file_size=1,
            attributes=attributes,
        )


@pytest.mark.parametrize("file_size", [-1, 0])
def test_build_fat32_short_file_entry_requires_positive_file_size(file_size):
    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 file size must be positive."),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=b"PHOTO   JPG",
            first_cluster=3,
            file_size=file_size,
        )


def test_build_fat32_short_file_entry_accepts_maximum_file_size():
    entry = build_fat32_short_file_entry(
        geometry=calculate_fat32_image_geometry(),
        raw_short_name=b"PHOTO   JPG",
        first_cluster=3,
        file_size=0xFFFFFFFF,
    )

    assert entry[28:32] == b"\xFF\xFF\xFF\xFF"


@pytest.mark.parametrize("file_size", [0x1_0000_0000, 0x1_0000_0001])
def test_build_fat32_short_file_entry_rejects_file_size_above_uint32(
    file_size,
):
    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 file size exceeds the 32-bit field size."
        ),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=b"PHOTO   JPG",
            first_cluster=3,
            file_size=file_size,
        )


@pytest.mark.parametrize("first_cluster", [-1, 0, 1])
def test_build_fat32_short_file_entry_requires_cluster_at_least_two(
    first_cluster,
):
    with pytest.raises(
        ValueError,
        match=_exact_error("FAT32 first cluster must be at least 2."),
    ):
        build_fat32_short_file_entry(
            geometry=calculate_fat32_image_geometry(),
            raw_short_name=b"PHOTO   JPG",
            first_cluster=first_cluster,
            file_size=1,
        )


def test_build_fat32_short_file_entry_rejects_root_directory_cluster():
    geometry = calculate_fat32_image_geometry()

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 file must not use the root directory cluster."
        ),
    ):
        build_fat32_short_file_entry(
            geometry=geometry,
            raw_short_name=b"PHOTO   JPG",
            first_cluster=geometry.boot_sector.root_directory_cluster,
            file_size=1,
        )


def test_build_fat32_short_file_entry_uses_geometry_root_cluster():
    geometry = calculate_fat32_image_geometry()
    geometry = replace(
        geometry,
        boot_sector=replace(
            geometry.boot_sector,
            root_directory_cluster=7,
        ),
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 file must not use the root directory cluster."
        ),
    ):
        build_fat32_short_file_entry(
            geometry=geometry,
            raw_short_name=b"PHOTO   JPG",
            first_cluster=7,
            file_size=1,
        )


@pytest.mark.parametrize("use_last_cluster", [False, True])
def test_build_fat32_short_file_entry_accepts_first_and_last_available_cluster(
    use_last_cluster,
):
    geometry = calculate_fat32_image_geometry()
    first_cluster = (
        geometry.layout.data_cluster_count + 1
        if use_last_cluster
        else 3
    )

    entry = build_fat32_short_file_entry(
        geometry=geometry,
        raw_short_name=b"PHOTO   JPG",
        first_cluster=first_cluster,
        file_size=1,
    )

    assert parse_fat32_short_directory_entry(entry).first_cluster == (
        first_cluster
    )


def test_build_fat32_short_file_entry_rejects_cluster_beyond_data_region():
    geometry = calculate_fat32_image_geometry()

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 first cluster exceeds the data region."
        ),
    ):
        build_fat32_short_file_entry(
            geometry=geometry,
            raw_short_name=b"PHOTO   JPG",
            first_cluster=geometry.layout.data_cluster_count + 2,
            file_size=1,
        )


@pytest.mark.parametrize(
    ("bytes_per_sector", "sectors_per_cluster"),
    [
        (512, 1),
        (512, 8),
        (1_024, 2),
        (4_096, 8),
    ],
)
def test_build_fat32_root_directory_cluster_uses_geometry_cluster_size(
    bytes_per_sector,
    sectors_per_cluster,
):
    geometry = calculate_fat32_image_geometry(
        bytes_per_sector=bytes_per_sector,
        sectors_per_cluster=sectors_per_cluster,
    )
    entry = build_fat32_short_file_entry(
        geometry=geometry,
        raw_short_name=b"PHOTO   JPG",
        first_cluster=3,
        file_size=1,
    )

    directory_cluster = build_fat32_root_directory_cluster(
        geometry=geometry,
        entries=(entry,),
    )

    assert len(directory_cluster) == (
        bytes_per_sector * sectors_per_cluster
    )
    assert directory_cluster[:32] == entry
    assert directory_cluster[32:] == bytes(
        geometry.layout.cluster_size_bytes - 32
    )


def test_build_fat32_root_directory_cluster_supports_empty_directory():
    geometry = calculate_fat32_image_geometry()

    directory_cluster = build_fat32_root_directory_cluster(
        geometry=geometry,
        entries=(),
    )

    assert directory_cluster == bytes(geometry.layout.cluster_size_bytes)
    assert tuple(iter_fat32_short_directory_entries(directory_cluster)) == ()


def test_build_fat32_root_directory_cluster_writes_one_entry_and_end_marker():
    geometry = calculate_fat32_image_geometry()
    entry = build_fat32_short_file_entry(
        geometry=geometry,
        raw_short_name=b"PHOTO   JPG",
        first_cluster=3,
        file_size=12_345,
    )

    directory_cluster = build_fat32_root_directory_cluster(
        geometry=geometry,
        entries=(entry,),
    )

    assert directory_cluster[:32] == entry
    assert directory_cluster[32] == 0
    assert directory_cluster[32:] == bytes(
        geometry.layout.cluster_size_bytes - 32
    )


def test_build_fat32_root_directory_cluster_preserves_multiple_entry_order():
    geometry = calculate_fat32_image_geometry()
    entries = (
        build_fat32_short_file_entry(
            geometry, b"FIRST   JPG", 3, 101
        ),
        build_fat32_short_file_entry(
            geometry, b"SECOND  JPG", 7, 202
        ),
        build_fat32_short_file_entry(
            geometry, b"THIRD   JPG", 9, 303
        ),
    )

    directory_cluster = build_fat32_root_directory_cluster(
        geometry=geometry,
        entries=entries,
    )

    assert directory_cluster[:96] == b"".join(entries)
    assert directory_cluster[96:] == bytes(
        geometry.layout.cluster_size_bytes - 96
    )
    assert tuple(
        parsed.raw_short_name
        for parsed in iter_fat32_short_directory_entries(directory_cluster)
    ) == (b"FIRST   JPG", b"SECOND  JPG", b"THIRD   JPG")


def test_build_fat32_root_directory_cluster_supports_full_capacity():
    geometry = calculate_fat32_image_geometry(
        bytes_per_sector=512,
        sectors_per_cluster=1,
    )
    entry_capacity = geometry.layout.cluster_size_bytes // 32
    entries = tuple(
        build_fat32_short_file_entry(
            geometry=geometry,
            raw_short_name=f"FILE{index:04d}JPG".encode("ascii"),
            first_cluster=3 + index,
            file_size=index + 1,
        )
        for index in range(entry_capacity)
    )

    directory_cluster = build_fat32_root_directory_cluster(
        geometry=geometry,
        entries=entries,
    )

    assert entry_capacity == 16
    assert directory_cluster == b"".join(entries)
    assert len(
        tuple(iter_fat32_short_directory_entries(directory_cluster))
    ) == entry_capacity


def test_build_fat32_root_directory_cluster_returns_immutable_bytes():
    directory_cluster = build_fat32_root_directory_cluster(
        geometry=calculate_fat32_image_geometry(),
        entries=(),
    )

    assert type(directory_cluster) is bytes


def test_build_fat32_root_directory_cluster_round_trips_with_iterator():
    geometry = calculate_fat32_image_geometry()
    entries = (
        build_fat32_short_file_entry(
            geometry, b"ONE     JPG", 3, 111
        ),
        build_fat32_short_file_entry(
            geometry, b"TWO     JPG", 5, 222, attributes=0x21
        ),
    )

    directory_cluster = build_fat32_root_directory_cluster(
        geometry=geometry,
        entries=entries,
    )

    assert tuple(iter_fat32_short_directory_entries(directory_cluster)) == (
        parse_fat32_short_directory_entry(entries[0]),
        parse_fat32_short_directory_entry(entries[1]),
    )


@pytest.mark.parametrize(
    "invalid_entries",
    [
        [],
        set(),
        b"",
        iter(()),
        None,
    ],
)
def test_build_fat32_root_directory_cluster_requires_tuple_container(
    invalid_entries,
):
    with pytest.raises(
        TypeError,
        match=_exact_error("FAT32 directory entries must be a tuple."),
    ):
        build_fat32_root_directory_cluster(
            geometry=calculate_fat32_image_geometry(),
            entries=invalid_entries,
        )


@pytest.mark.parametrize("cluster_size_bytes", [-32, 0, 31, 33])
def test_build_fat32_root_directory_cluster_rejects_invalid_cluster_size(
    cluster_size_bytes,
):
    geometry = calculate_fat32_image_geometry()
    geometry = replace(
        geometry,
        layout=replace(
            geometry.layout,
            cluster_size_bytes=cluster_size_bytes,
        ),
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 root directory cluster size must be a positive multiple "
            "of 32 bytes."
        ),
    ):
        build_fat32_root_directory_cluster(geometry=geometry, entries=())


def test_build_fat32_root_directory_cluster_rejects_over_capacity():
    geometry = calculate_fat32_image_geometry(
        bytes_per_sector=512,
        sectors_per_cluster=1,
    )
    entry_capacity = geometry.layout.cluster_size_bytes // 32
    entries = tuple(
        build_fat32_short_file_entry(
            geometry=geometry,
            raw_short_name=f"FILE{index:04d}JPG".encode("ascii"),
            first_cluster=3 + index,
            file_size=index + 1,
        )
        for index in range(entry_capacity + 1)
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 directory entries exceed the root directory cluster "
            "capacity."
        ),
    ):
        build_fat32_root_directory_cluster(
            geometry=geometry,
            entries=entries,
        )


@pytest.mark.parametrize(
    "invalid_entry",
    [
        bytearray(32),
        memoryview(bytes(32)),
        "PHOTO   JPG",
        None,
    ],
)
def test_build_fat32_root_directory_cluster_requires_bytes_entries(
    invalid_entry,
):
    with pytest.raises(
        TypeError,
        match=_exact_error("FAT32 directory entry must be bytes."),
    ):
        build_fat32_root_directory_cluster(
            geometry=calculate_fat32_image_geometry(),
            entries=(invalid_entry,),
        )


@pytest.mark.parametrize("invalid_entry", [b"", bytes(31), bytes(33)])
def test_build_fat32_root_directory_cluster_requires_32_byte_entries(
    invalid_entry,
):
    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 directory entry must contain exactly 32 bytes."
        ),
    ):
        build_fat32_root_directory_cluster(
            geometry=calculate_fat32_image_geometry(),
            entries=(invalid_entry,),
        )


def test_build_fat32_root_directory_cluster_propagates_end_marker_error():
    with pytest.raises(
        ValueError,
        match=_exact_error(
            "End-of-directory marker is not a short directory entry."
        ),
    ):
        build_fat32_root_directory_cluster(
            geometry=calculate_fat32_image_geometry(),
            entries=(bytes(32),),
        )


def test_build_fat32_root_directory_cluster_propagates_lfn_error():
    geometry = calculate_fat32_image_geometry()
    malformed_entry = bytearray(
        build_fat32_short_file_entry(
            geometry, b"PHOTO   JPG", 3, 1
        )
    )
    malformed_entry[11] = 0x0F

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "Long file name record is not a short directory entry."
        ),
    ):
        build_fat32_root_directory_cluster(
            geometry=geometry,
            entries=(bytes(malformed_entry),),
        )


def test_build_fat32_root_directory_cluster_propagates_cluster_error():
    geometry = calculate_fat32_image_geometry()
    malformed_entry = bytearray(
        build_fat32_short_file_entry(
            geometry, b"PHOTO   JPG", 3, 1
        )
    )
    malformed_entry[20:22] = b"\x00\x00"
    malformed_entry[26:28] = b"\x01\x00"

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 directory entry contains an invalid first cluster."
        ),
    ):
        build_fat32_root_directory_cluster(
            geometry=geometry,
            entries=(bytes(malformed_entry),),
        )


def test_build_fat32_root_directory_cluster_rejects_duplicate_short_names():
    geometry = calculate_fat32_image_geometry()
    first_entry = build_fat32_short_file_entry(
        geometry=geometry,
        raw_short_name=b"PHOTO   JPG",
        first_cluster=3,
        file_size=100,
    )
    duplicate_name_entry = build_fat32_short_file_entry(
        geometry=geometry,
        raw_short_name=b"PHOTO   JPG",
        first_cluster=7,
        file_size=200,
        attributes=0x21,
    )

    with pytest.raises(
        ValueError,
        match=_exact_error(
            "FAT32 root directory contains duplicate short names."
        ),
    ):
        build_fat32_root_directory_cluster(
            geometry=geometry,
            entries=(first_entry, duplicate_name_entry),
        )
