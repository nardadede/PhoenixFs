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
        no length field, the segment length is invalid
    """
    if marker_offset < 0:
        raise ValueError("Marker offset must be a non-negative value")
    if marker_offset + 2 > len(data):
        raise EOFError("Incomplete JPEG marker")
    if data[marker_offset] != 0xFF:
        raise ValueError("Marker offset does not point to a valid JPEG marker. Marker must start with 0xFF")
    marker_code = data[marker_offset + 1]
    if marker_code in (0x00, 0xFF):
        raise ValueError("Invalid JPEG marker code")

    if marker_code == 0x01 or 0xD0 <= marker_code <= 0xD9:
        raise ValueError("This JPEG marker has no length field")

    if marker_offset + 4 > len(data):
        raise EOFError("Incomplete segment length field")

    length_bytes = data[marker_offset + 2:marker_offset + 4]
    segment_length = int.from_bytes(length_bytes, byteorder="big") # FF E1 00 04 11 22 --- 00 04 -> int 4 oluyor

    if segment_length < 2:
        raise ValueError("JPEG segment length cannot be less than 2")

    return segment_length

def get_segment_end(
    data: bytes,
    marker_offset: int,
) -> int:
    """
    Calculate and validate the exclusive end position of a JPEG segment.

    :param data: Bytes containing the JPEG segment.
    :param marker_offset: Index where the two-byte marker begins.
    :return: Index immediately after the complete JPEG segment.
    :raises ValueError: If the marker or declared segment length is invalid.
    :raises EOFError: If the complete segment is not available in data.
    """
    segment_length = read_segment_length(data, marker_offset)
    segment_end = marker_offset + 2 + segment_length
    if segment_end > len(data):
        raise EOFError("JPEG segment is incomplete")
    return segment_end

def read_segment_payload(
    data: bytes,
    marker_offset: int,
) -> bytes:
    """
    Read the payload of a complete length-bearing JPEG segment.

    :param data: Bytes containing the JPEG segment.
    :param marker_offset: Index where the two-byte marker begins.
    :return: Segment payload without the marker and length field.
    :raises ValueError: If the marker or declared length is invalid.
    :raises EOFError: If the complete segment is not available in data.
    """
    segment_end = get_segment_end(data, marker_offset)
    payload_start = marker_offset + 4
    return data[payload_start:segment_end]

def read_sof0_dimensions(
    data: bytes,
    marker_offset: int,
) -> tuple[int, int]:
    """
    Read image dimensions from a baseline JPEG SOF0 segment.

    :param data: Bytes containing the complete SOF0 segment.
    :param marker_offset: Index where the FF C0 marker begins.
    :return: Image dimensions as a (width, height) tuple.
    :raises ValueError: If the segment is not SOF0 or its fields are invalid.
    :raises EOFError: If the complete segment is not available in data.
    """
    payload = read_segment_payload(data, marker_offset)

    if data[marker_offset + 1] != 0xC0:
        raise ValueError("Marker is not a SOF0 segment")
    if len(payload) < 6:
        raise ValueError("SOF0 payload is too short.")
    sample_precision = payload[0]
    height = int.from_bytes(payload[1:3], byteorder="big")
    width = int.from_bytes(payload[3:5], byteorder="big")
    component_count = payload[5]
    if sample_precision != 8:
        raise ValueError("Only 8-bit baseline JPEG is supported")
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions in SOF0 segment")
    if component_count == 0:
        raise ValueError("SOF0 must contain at least one component")
    expected_payload_length = 6 + component_count * 3
    if len(payload) != expected_payload_length:
        raise ValueError(
            "SOF0 payload length does not match component count"
        )
    return width, height