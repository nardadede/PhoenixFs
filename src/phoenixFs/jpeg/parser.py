def read_segment_length(
    data: bytes,
    marker_offset: int,
) -> int:
    """
    Read and validate the length field following a JPEG marker.

    :param data: Bytes containing the JPEG data.
    :param marker_offset: Index where the two-byte marker begins.
    :return: Segment length including its two-byte length field.
    :raises ValueError: If the offset or marker is invalid, the marker has
        no length field, the segment length is invalid, or the segment
        exceeds the available data.
    """
    if marker_offset < 0:
        raise ValueError("Marker offset must be a non-negative value")
    if data[marker_offset] != 0xFF:
        raise ValueError("Marker offset does not point to a valid JPEG marker")
    if len(marker_offset) < 2:
        raise ValueError("End of data reached before reading the marker length field")