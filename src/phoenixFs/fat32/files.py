from .clusters import read_cluster
from .fat import read_fat32_cluster_chain
from .layout import Fat32Layout


def read_fat32_file_data(
    disk_data: bytes,
    layout: Fat32Layout,
    first_cluster: int,
    file_size: int,
) -> bytes:
    """
    Read the exact bytes of a file through its FAT32 cluster chain.

    :param disk_data: Complete disk image bytes.
    :param layout: Calculated FAT32 volume layout.
    :param first_cluster: First cluster recorded in the directory entry.
    :param file_size: Exact file size recorded in the directory entry.
    :return: File bytes without trailing cluster slack.
    :raises ValueError: If the file metadata and cluster chain are inconsistent.
    :raises EOFError: If the cluster chain or disk data is incomplete.
    """
    if file_size < 0:
        raise ValueError("FAT32 file size must not be negative.")
    if file_size == 0:
        if first_cluster == 0:
            return b""
        else:
            raise ValueError("Empty FAT32 file must have first cluster 0.")
    cluster_chain = read_fat32_cluster_chain(
        disk_data=disk_data,
        layout=layout,
        first_cluster=first_cluster,
    )
    required_cluster_count = (file_size + layout.cluster_size_bytes - 1) // layout.cluster_size_bytes
    if len(cluster_chain) < required_cluster_count:
        raise EOFError("FAT32 cluster chain is shorter than the file size.")
    if len(cluster_chain) > required_cluster_count:
        raise ValueError("FAT32 cluster chain is longer than the file size requires.")
    parts: list[bytes] = []
    for cluster_number in cluster_chain:
        cluster = read_cluster(
            disk_data=disk_data, 
            layout=layout, 
            cluster_number=cluster_number
        )
        parts.append(cluster)
    return b"".join(parts)[:file_size]
        