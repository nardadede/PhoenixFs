from .layout import Fat32Layout, cluster_to_byte_offset

def read_cluster(
    disk_data: bytes,
    layout: Fat32Layout,
    cluster_number: int,
) -> bytes:
    """
    Read one FAT32 data cluster from a disk image.

    :param disk_data: Complete disk image bytes.
    :param layout: Calculated FAT32 volume layout.
    :param cluster_number: FAT32 data cluster number to read.
    :return: Complete bytes of the selected cluster.
    :raises ValueError: If the cluster number is outside the data region.
    :raises EOFError: If the complete cluster is not available in the disk image.
    """
    cluster_start = cluster_to_byte_offset(
        layout=layout,
        cluster_number=cluster_number,
    )
    cluster_end = cluster_start + layout.cluster_size_bytes
    if cluster_end > len(disk_data):
        raise EOFError("FAT32 cluster exceeds the disk image size.")
    return disk_data[cluster_start:cluster_end]