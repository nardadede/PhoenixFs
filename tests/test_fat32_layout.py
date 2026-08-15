import pytest

from src.phoenixFs.fat32.boot_sector import Fat32BootSector
from src.phoenixFs.fat32.layout import (
    Fat32Layout,
    calculate_fat32_layout,
    cluster_to_byte_offset,
)


def _build_boot_sector(
    *,
    total_sectors: int = 1_000_000,
    sectors_per_cluster: int = 8,
    sectors_per_fat: int = 1_000,
    root_directory_cluster: int = 2,
) -> Fat32BootSector:
    return Fat32BootSector(
        bytes_per_sector=512,
        sectors_per_cluster=sectors_per_cluster,
        reserved_sector_count=32,
        fat_count=2,
        total_sectors=total_sectors,
        sectors_per_fat=sectors_per_fat,
        root_directory_cluster=root_directory_cluster,
    )


def test_calculate_fat32_layout_returns_expected_geometry():
    layout = calculate_fat32_layout(
        _build_boot_sector(),
        volume_start_byte_offset=1_048_576,
    )

    assert layout == Fat32Layout(
        volume_start_byte_offset=1_048_576,
        fat_start_byte_offset=1_064_960,
        data_start_byte_offset=2_088_960,
        cluster_size_bytes=4_096,
        data_cluster_count=124_746,
    )


def test_calculate_fat32_layout_supports_raw_volume_at_offset_zero():
    layout = calculate_fat32_layout(
        _build_boot_sector(),
        volume_start_byte_offset=0,
    )

    assert layout.volume_start_byte_offset == 0
    assert layout.fat_start_byte_offset == 16_384
    assert layout.data_start_byte_offset == 1_040_384


def test_calculate_fat32_layout_rounds_down_partial_cluster():
    first_data_sector = 32 + 2 * 1_000
    total_sectors = first_data_sector + 65_525 * 8 + 7

    layout = calculate_fat32_layout(
        _build_boot_sector(total_sectors=total_sectors),
        volume_start_byte_offset=0,
    )

    assert layout.data_cluster_count == 65_525


def test_calculate_fat32_layout_rejects_negative_volume_start():
    with pytest.raises(ValueError, match="must not be negative"):
        calculate_fat32_layout(
            _build_boot_sector(),
            volume_start_byte_offset=-1,
        )


@pytest.mark.parametrize("total_sectors", [2_032, 2_031])
def test_calculate_fat32_layout_rejects_regions_without_data_space(
    total_sectors,
):
    with pytest.raises(ValueError, match="regions exceed the total sector count"):
        calculate_fat32_layout(
            _build_boot_sector(total_sectors=total_sectors),
            volume_start_byte_offset=0,
        )


def test_calculate_fat32_layout_rejects_non_fat32_cluster_count():
    first_data_sector = 32 + 2 * 1_000
    total_sectors = first_data_sector + 65_524 * 8

    with pytest.raises(ValueError, match="enough data clusters for FAT32"):
        calculate_fat32_layout(
            _build_boot_sector(total_sectors=total_sectors),
            volume_start_byte_offset=0,
        )


def test_calculate_fat32_layout_rejects_cluster_count_above_fat32_limit():
    first_data_sector = 32 + 2 * 1_000
    total_sectors = first_data_sector + 0x0FFFFFF6

    with pytest.raises(ValueError, match="exceeds the supported maximum"):
        calculate_fat32_layout(
            _build_boot_sector(
                total_sectors=total_sectors,
                sectors_per_cluster=1,
            ),
            volume_start_byte_offset=0,
        )


def test_calculate_fat32_layout_accepts_maximum_supported_cluster_count():
    data_cluster_count = 0x0FFFFFF5
    sectors_per_fat = 2_097_152
    first_data_sector = 32 + 2 * sectors_per_fat

    layout = calculate_fat32_layout(
        _build_boot_sector(
            total_sectors=first_data_sector + data_cluster_count,
            sectors_per_cluster=1,
            sectors_per_fat=sectors_per_fat,
        ),
        volume_start_byte_offset=0,
    )

    assert layout.data_cluster_count == data_cluster_count


def test_calculate_fat32_layout_accepts_exact_fat_entry_capacity():
    sectors_per_fat = 512
    first_data_sector = 32 + 2 * sectors_per_fat
    data_cluster_count = 65_534
    total_sectors = first_data_sector + data_cluster_count

    layout = calculate_fat32_layout(
        _build_boot_sector(
            total_sectors=total_sectors,
            sectors_per_cluster=1,
            sectors_per_fat=sectors_per_fat,
        ),
        volume_start_byte_offset=0,
    )

    assert layout.data_cluster_count == data_cluster_count


def test_calculate_fat32_layout_rejects_fat_without_enough_entries():
    sectors_per_fat = 511
    first_data_sector = 32 + 2 * sectors_per_fat
    data_cluster_count = 65_525
    total_sectors = first_data_sector + data_cluster_count

    with pytest.raises(ValueError, match="table is too small"):
        calculate_fat32_layout(
            _build_boot_sector(
                total_sectors=total_sectors,
                sectors_per_cluster=1,
                sectors_per_fat=sectors_per_fat,
            ),
            volume_start_byte_offset=0,
        )


def test_calculate_fat32_layout_rejects_root_cluster_outside_data_region():
    with pytest.raises(ValueError, match="root directory cluster is outside"):
        calculate_fat32_layout(
            _build_boot_sector(root_directory_cluster=124_748),
            volume_start_byte_offset=0,
        )


def test_calculate_fat32_layout_accepts_root_at_last_data_cluster():
    layout = calculate_fat32_layout(
        _build_boot_sector(root_directory_cluster=124_747),
        volume_start_byte_offset=0,
    )

    assert layout.data_cluster_count == 124_746


def _build_layout() -> Fat32Layout:
    return Fat32Layout(
        volume_start_byte_offset=1_024,
        fat_start_byte_offset=2_048,
        data_start_byte_offset=8_192,
        cluster_size_bytes=4_096,
        data_cluster_count=10,
    )


def test_cluster_to_byte_offset_maps_cluster_two_to_data_start():
    assert cluster_to_byte_offset(_build_layout(), 2) == 8_192


def test_cluster_to_byte_offset_advances_by_cluster_size():
    assert cluster_to_byte_offset(_build_layout(), 5) == 20_480


def test_cluster_to_byte_offset_accepts_last_data_cluster():
    assert cluster_to_byte_offset(_build_layout(), 11) == 45_056


@pytest.mark.parametrize("cluster_number", [-1, 0, 1])
def test_cluster_to_byte_offset_rejects_reserved_cluster_numbers(
    cluster_number,
):
    with pytest.raises(ValueError, match="must be at least 2"):
        cluster_to_byte_offset(_build_layout(), cluster_number)


def test_cluster_to_byte_offset_rejects_cluster_beyond_data_region():
    with pytest.raises(ValueError, match="exceeds the data region"):
        cluster_to_byte_offset(_build_layout(), 12)
