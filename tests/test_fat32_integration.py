from src.phoenixFs.fat32.files import read_fat32_file_data
from src.phoenixFs.fat32.layout import Fat32Layout
from src.phoenixFs.jpeg.parser import parse_baseline_jpeg
from tests.jpeg_samples import REAL_BASELINE_JPEG


def test_fragmented_fat32_chain_reconstructs_parseable_jpeg():
    cluster_size = 128
    cluster_order = (2, 7, 4, 9, 3, 6)
    layout = Fat32Layout(
        volume_start_byte_offset=0,
        fat_start_byte_offset=0,
        data_start_byte_offset=64,
        cluster_size_bytes=cluster_size,
        data_cluster_count=8,
    )
    disk_data = bytearray(
        layout.data_start_byte_offset
        + layout.data_cluster_count * cluster_size
    )

    for current_cluster, next_cluster in zip(
        cluster_order,
        cluster_order[1:],
    ):
        entry_offset = layout.fat_start_byte_offset + current_cluster * 4
        disk_data[entry_offset : entry_offset + 4] = next_cluster.to_bytes(
            4,
            byteorder="little",
        )

    final_entry_offset = (
        layout.fat_start_byte_offset + cluster_order[-1] * 4
    )
    disk_data[final_entry_offset : final_entry_offset + 4] = (
        0x0FFFFFFF
    ).to_bytes(4, byteorder="little")

    for chunk_index, cluster_number in enumerate(cluster_order):
        chunk_start = chunk_index * cluster_size
        chunk = REAL_BASELINE_JPEG[chunk_start : chunk_start + cluster_size]
        cluster_offset = (
            layout.data_start_byte_offset
            + (cluster_number - 2) * cluster_size
        )
        disk_data[cluster_offset : cluster_offset + len(chunk)] = chunk

    reconstructed = read_fat32_file_data(
        bytes(disk_data),
        layout,
        first_cluster=cluster_order[0],
        file_size=len(REAL_BASELINE_JPEG),
    )
    jpeg_info = parse_baseline_jpeg(reconstructed, 0)

    assert reconstructed == REAL_BASELINE_JPEG
    assert jpeg_info.jpeg_end_exclusive == len(reconstructed)
    assert (jpeg_info.width, jpeg_info.height) == (8, 8)
