from .geometry import Fat32ImageGeometry


def write_fat32_entry(
    fat_table: bytearray,
    geometry: Fat32ImageGeometry,
    cluster_number: int,
    entry_value: int,
) -> None:
    """
    Write one 28-bit value into a mutable FAT32 table.

    :param fat_table: One complete mutable FAT32 table.
    :param geometry: Calculated FAT32 disk-image geometry.
    :param cluster_number: Data cluster whose FAT entry will be updated.
    :param entry_value: New masked 28-bit FAT32 entry value.
    :return: None.
    :raises TypeError: If the FAT table is not mutable.
    :raises ValueError: If the geometry, table size, cluster number, or entry value is invalid.
    """
    if not isinstance(fat_table, bytearray):
        raise TypeError("FAT32 table must be a bytearray.")
    boot = geometry.boot_sector
    layout = geometry.layout
    if boot.bytes_per_sector not in (512, 1024, 2048, 4096):
        raise ValueError("Invalid bytes per sector.")
    if boot.sectors_per_fat <= 0:
        raise ValueError("FAT32 sectors per FAT must be positive.")
    if layout.data_cluster_count <= 0:
        raise ValueError("FAT32 data cluster count must be positive.")
    expected_table_size = boot.sectors_per_fat * boot.bytes_per_sector
    entry_capacity = expected_table_size // 4
    required_entry_count = layout.data_cluster_count + 2
    if entry_capacity < required_entry_count:
        raise ValueError("FAT32 table is too small for the data cluster count.")
    if len(fat_table) != expected_table_size:
        raise ValueError("FAT32 table size does not match the image geometry.")
    if cluster_number < 2:
        raise ValueError("FAT32 cluster number must be at least 2.")
    if cluster_number > layout.data_cluster_count + 1:
        raise ValueError("FAT32 cluster number exceeds the data region.")
    if entry_value < 0 or entry_value > 0x0FFFFFFF:
        raise ValueError("FAT32 entry value must fit within 28 bits.")
    entry_offset = cluster_number * 4
    entry_end = entry_offset + 4
    existing_value = int.from_bytes(
        fat_table[entry_offset:entry_end],
        byteorder="little",
    )
    reserved_high_bits = existing_value & 0xF0000000
    new_value = reserved_high_bits | entry_value
    fat_table[entry_offset:entry_end] = new_value.to_bytes(
        4,
        byteorder="little",
    )


def allocate_fat32_cluster_chain(
    fat_table: bytearray,
    geometry: Fat32ImageGeometry,
    cluster_order: tuple[int, ...],
) -> None:
    """
    Allocate and link an ordered cluster chain in one mutable FAT32 table.

    :param fat_table: One complete mutable FAT32 table.
    :param geometry: Calculated FAT32 disk-image geometry.
    :param cluster_order: Ordered free data clusters to allocate.
    :return: None.
    :raises TypeError: If the FAT table is not mutable.
    :raises ValueError: If the FAT table or cluster chain is invalid.
    """
    if not isinstance(fat_table, bytearray):
        raise TypeError("FAT32 table must be a bytearray.")

    boot = geometry.boot_sector
    layout = geometry.layout
    if boot.bytes_per_sector not in (512, 1024, 2048, 4096):
        raise ValueError("Invalid bytes per sector.")
    if boot.sectors_per_fat <= 0:
        raise ValueError("FAT32 sectors per FAT must be positive.")
    if layout.data_cluster_count <= 0:
        raise ValueError("FAT32 data cluster count must be positive.")
    expected_table_size = boot.sectors_per_fat * boot.bytes_per_sector
    entry_capacity = expected_table_size // 4
    required_entry_count = layout.data_cluster_count + 2
    if entry_capacity < required_entry_count:
        raise ValueError("FAT32 table is too small for the data cluster count.")
    if len(fat_table) != expected_table_size:
        raise ValueError("FAT32 table size does not match the image geometry.")
    if not cluster_order:
        raise ValueError("FAT32 cluster chain must not be empty.")
    maximum_cluster_number = layout.data_cluster_count + 1
    for cluster_number in cluster_order:
        if cluster_number < 2:
            raise ValueError("FAT32 cluster number must be at least 2.")
        if cluster_number > maximum_cluster_number:
            raise ValueError("FAT32 cluster number exceeds the data region.")
    if len(set(cluster_order)) != len(cluster_order):
        raise ValueError("FAT32 cluster chain must not contain duplicate clusters.")
    if boot.root_directory_cluster in cluster_order:
        raise ValueError("FAT32 cluster chain must not include the root directory cluster.")

    for cluster_number in cluster_order:
        entry_offset = cluster_number * 4
        entry_end = entry_offset + 4
        existing_value = int.from_bytes(
            fat_table[entry_offset:entry_end],
            byteorder="little",
        )
        if existing_value & 0x0FFFFFFF:
            raise ValueError("FAT32 cluster chain contains an allocated cluster.")

    for index in range(len(cluster_order) - 1):
        current_cluster = cluster_order[index]
        next_cluster = cluster_order[index + 1]
        write_fat32_entry(
            fat_table=fat_table,
            geometry=geometry,
            cluster_number=current_cluster,
            entry_value=next_cluster,
        )
    write_fat32_entry(
        fat_table=fat_table,
        geometry=geometry,
        cluster_number=cluster_order[-1],
        entry_value=0x0FFFFFFF,
    )
