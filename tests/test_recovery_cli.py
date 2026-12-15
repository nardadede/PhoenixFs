import subprocess
import sys

import pytest

from src.phoenixFs.fat32.layout import cluster_to_byte_offset
from src.phoenixFs.fragdrive.directory_builder import (
    build_fat32_root_directory_cluster,
    build_fat32_short_file_entry,
)
from src.phoenixFs.fragdrive.geometry import calculate_fat32_image_geometry
from src.phoenixFs.fragdrive.image_builder import build_empty_fat32_image
from tests.jpeg_samples import REAL_BASELINE_JPEG


def run_cli(image, output, *options):
    return subprocess.run(
        [sys.executable, "-m", "src.phoenixFs", str(image), str(output), *options],
        capture_output=True, text=True,
    )


@pytest.mark.parametrize("with_entry", [True, False])
def test_cli_recovers_fragmented_jpeg(tmp_path, with_entry):
    geometry = calculate_fat32_image_geometry(sectors_per_cluster=1)
    disk = bytearray(build_empty_fat32_image(geometry))
    volume = geometry.layout.volume_start_byte_offset
    assert disk[volume:volume + 1024] == disk[volume + 3072:volume + 4096]
    fat = geometry.layout.fat_start_byte_offset
    size = geometry.boot_sector.sectors_per_fat * 512
    assert disk[fat:fat + size] == disk[fat + size:fat + 2 * size]
    entry = build_fat32_short_file_entry(geometry, b"PHOTO   JPG", 7, len(REAL_BASELINE_JPEG))
    root = build_fat32_root_directory_cluster(geometry, (b"\xe5" + entry[1:],))
    start = cluster_to_byte_offset(geometry.layout, geometry.boot_sector.root_directory_cluster)
    if with_entry:
        disk[start:start + len(root)] = root
    assert 512 < len(REAL_BASELINE_JPEG) <= 1024
    for cluster, fragment in ((7, REAL_BASELINE_JPEG[:512]), (3, REAL_BASELINE_JPEG[512:])):
        start = cluster_to_byte_offset(geometry.layout, cluster)
        disk[start:start + len(fragment)] = fragment
    image = tmp_path / "fragmented.img"
    output = tmp_path / "recovered"
    image.write_bytes(disk)
    result = run_cli(image, output)
    assert result.returncode == 0, result.stderr
    source = "directory" if with_entry else "signature"
    assert f"source={source}" in result.stdout
    candidate, = output.iterdir()
    assert candidate.read_bytes() == REAL_BASELINE_JPEG
    assert run_cli(image, output).returncode == 1
    assert image.read_bytes() == disk


def test_cli_rejects_invalid_image(tmp_path):
    image = tmp_path / "bad.img"
    image.write_bytes(b"bad")
    output = tmp_path / "recovered"
    result = run_cli(image, output)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert not output.exists()


def test_large_and_adjacent_jpegs_are_not_cross_joined(tmp_path):
    geometry = calculate_fat32_image_geometry(sectors_per_cluster=1)
    disk = bytearray(build_empty_fat32_image(geometry))
    # APP payload contains an embedded EOI. The real EOI crosses a cluster boundary.
    jpeg = REAL_BASELINE_JPEG
    payload = b"\xff\xd9" + bytes(39996)
    segment = b"\xff\xe1" + (40000).to_bytes(2, "big") + payload
    padding = 512 * 140 + 1 - len(jpeg) - len(segment)
    large = jpeg[:2] + segment + jpeg[2:-2] + b"x" * padding + jpeg[-2:]
    assert len(large) % 512 == 1
    for cluster, data in [(3, large), (144, jpeg), (146, jpeg)]:
        start = cluster_to_byte_offset(geometry.layout, cluster)
        disk[start:start + len(data)] = data
    image = tmp_path / "large.img"
    output = tmp_path / "out"
    image.write_bytes(disk)
    result = run_cli(image, output, "--max-clusters", "1")
    assert result.returncode == 0, result.stderr
    assert sorted(f.read_bytes() for f in output.iterdir()) == sorted([large, jpeg, jpeg])


def test_active_fat_blocks_recovery_across_allocated_cluster(tmp_path):
    geometry = calculate_fat32_image_geometry(sectors_per_cluster=1)
    layout = geometry.layout
    disk = bytearray(build_empty_fat32_image(geometry))
    disk[layout.volume_start_byte_offset + 40] = 0x81
    second = layout.fat_start_byte_offset + geometry.boot_sector.sectors_per_fat * 512
    disk[second + 16:second + 20] = b"\xff" * 4
    start = cluster_to_byte_offset(layout, 3)
    disk[start:start + len(REAL_BASELINE_JPEG)] = REAL_BASELINE_JPEG
    image = tmp_path / "allocated.img"
    output = tmp_path / "out"
    image.write_bytes(disk)
    assert run_cli(image, output).returncode == 0
    assert not list(output.iterdir())


def test_fragment_budget_preserves_completed_files(tmp_path):
    geometry = calculate_fat32_image_geometry(sectors_per_cluster=1)
    disk = bytearray(build_empty_fat32_image(geometry))
    jpeg = REAL_BASELINE_JPEG
    for cluster, data in [(3, jpeg), (6, jpeg[512:]), (10, jpeg[:512])]:
        start = cluster_to_byte_offset(geometry.layout, cluster)
        disk[start:start + len(data)] = data
    image = tmp_path / "partial.img"
    output = tmp_path / "out"
    image.write_bytes(disk)
    result = run_cli(image, output, "--max-attempts", "1")
    assert result.returncode == 2
    assert "fragmented search incomplete" in result.stderr
    assert (output / "p1-c3-1.jpg").read_bytes() == jpeg


def test_three_fragments_with_split_end_marker(tmp_path):
    geometry = calculate_fat32_image_geometry(sectors_per_cluster=1)
    disk = bytearray(build_empty_fat32_image(geometry))
    jpeg = REAL_BASELINE_JPEG
    jpeg = jpeg[:-2] + b"x" * (1025 - len(jpeg)) + jpeg[-2:]
    for number, cluster in enumerate((10, 6, 3)):
        part = jpeg[number * 512:(number + 1) * 512]
        start = cluster_to_byte_offset(geometry.layout, cluster)
        disk[start:start + len(part)] = part
    image = tmp_path / "split.img"
    output = tmp_path / "out"
    image.write_bytes(disk)
    result = run_cli(image, output)
    assert result.returncode == 0, result.stderr
    assert "clusters=(10, 6, 3)" in result.stdout
    candidate, = output.iterdir()
    assert candidate.read_bytes() == jpeg
