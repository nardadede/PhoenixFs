from collections.abc import Iterator

def read_marker_code(
    data: bytes,
    marker_offset: int,
) -> int:
    """
    Read and validate a two-byte JPEG marker code.

    :param data: Bytes containing the JPEG marker.
    :param marker_offset: Index where the two-byte marker begins.
    :return: The second marker byte as an integer.
    :raises ValueError: If the offset or marker is invalid.
    :raises EOFError: If the complete two-byte marker is unavailable.
    """
    if marker_offset < 0:
        raise ValueError("Marker offset must be a non-negative value")
    if len(data) < marker_offset + 2:
        raise EOFError("Incomplete JPEG marker")
    if data[marker_offset] != 0xFF:
        raise ValueError("Marker must start with 0xFF")
    marker_code = data[marker_offset + 1]
    if marker_code == 0xFF or marker_code == 0x00:
        raise ValueError("Invalid JPEG marker code")
    return marker_code

    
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
    marker_code = read_marker_code(data, marker_offset)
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
    marker_code = read_marker_code(data, marker_offset)
    if marker_code != 0xC0:
        raise ValueError("Marker is not a SOF0 segment")
    payload = read_segment_payload(data, marker_offset)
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

def iter_header_segments(
    data: bytes,
    soi_offset: int,
) -> Iterator[tuple[int, int]]:
    """
    Iterate over JPEG header segments from after SOI through SOS.

    :param data: Bytes containing JPEG data.
    :param soi_offset: Index where the FF D8 SOI marker begins.
    :yield: Tuples containing (marker_offset, marker_code).
    :raises ValueError: If SOI is invalid or EOI appears before SOS.
    :raises EOFError: If a marker or segment is incomplete.
    """
    soi_marker = read_marker_code(data, soi_offset)
    if soi_marker != 0xD8:
        raise ValueError("Expected SOI marker at soi_offset")
    current_offset = soi_offset + 2
    while True:
        marker_code = read_marker_code(data, current_offset)
        if marker_code == 0xD9:
            raise ValueError("EOI marker found before SOS")
        if marker_code == 0xDA:
            yield current_offset, marker_code
            return
        segment_end = get_segment_end(data, current_offset)
        yield current_offset, marker_code
        current_offset = segment_end


def read_sos_scan_start(
    data: bytes,
    sos_offset: int,
) -> int:
    """
    Validate a baseline JPEG SOS segment and locate the scan data start.

    :param data: Bytes containing the complete SOS segment.
    :param sos_offset: Index where the FF DA SOS marker begins.
    :return: Index where the entropy-coded scan data begins.
    :raises ValueError: If the marker or SOS payload is invalid.
    :raises EOFError: If the complete SOS segment is unavailable.
    """
    marker_code = read_marker_code(data, sos_offset)
    if marker_code != 0xDA:
        raise ValueError("Marker is not a SOS segment.")
    segment_payload = read_segment_payload(data, sos_offset)
    if len(segment_payload) < 6:
        raise ValueError("SOS payload is too short.")
    scan_component_count = segment_payload[0]
    if scan_component_count == 0:
        raise ValueError("SOS must contain at least one scan component.")
    expected_payload_length = 4 + scan_component_count * 2
    if len(segment_payload) != expected_payload_length:
        raise ValueError("SOS payload length does not match component count.")
    if segment_payload[expected_payload_length-3:expected_payload_length] != b"\x00\x3F\x00":
        raise ValueError("Only baseline sequential SOS parameters are supported.")
    return get_segment_end(data, sos_offset)


def find_scan_end(
    data: bytes,
    scan_start: int,
) -> int:
    """
    Find the first real JPEG marker after entropy-coded scan data.

    :param data: Bytes containing JPEG scan data and following markers.
    :param scan_start: Index where entropy-coded scan data begins.
    :return: Index of the FF byte beginning the next real JPEG marker.
    :raises ValueError: If scan_start is outside the available data.
    :raises EOFError: If the scan ends with an incomplete marker or no
        following marker is found.
    """
    if scan_start < 0 or scan_start > len(data):
        raise ValueError("Scan start is out of bounds.")
    current_offset = scan_start
    while current_offset < len(data):
        if data[current_offset]!= 0xFF:
            current_offset = current_offset + 1
            continue
        elif data[current_offset] == 0xFF and current_offset + 1 >= len(data):
            raise EOFError("Incomplete marker at end of scan data.")
        elif data[current_offset] == 0xFF and data[current_offset + 1] == 0x00:
            current_offset = current_offset + 2
            continue
        elif data[current_offset] == 0xFF and data[current_offset + 1] in range(0xD0, 0xD7 + 1):
            current_offset = current_offset + 2
            continue
        elif data[current_offset] == 0xFF and data[current_offset + 1] == 0xFF:
            current_offset = current_offset + 1
            continue
        return current_offset
    raise EOFError("JPEG scan end marker was not found.")
    
def validate_baseline_jpeg_structure(
    data: bytes,
    soi_offset: int,
) -> bool:
    """
    Validate the structure of a baseline sequential single-scan JPEG.

    :param data: Bytes containing JPEG data.
    :param soi_offset: Index where the expected FF D8 SOI marker begins.
    :return: True if the supported JPEG structure is valid, otherwise False.
    """
    sos_offset: int | None = None
    sof0_found = False
    try:
        for marker_offset, marker_code in iter_header_segments(data, soi_offset):
                if marker_code == 0xC0:
                    if sof0_found is True:
                        return False
                    read_sof0_dimensions(data, marker_offset)
                    sof0_found = True
                if marker_code == 0xC2:
                    return False
                if marker_code == 0xDA:
                    sos_offset = marker_offset
        if sos_offset is None or sof0_found is False:
            return False
        scan_start = read_sos_scan_start(data, sos_offset)
        scan_end = find_scan_end(data, scan_start)
        if read_marker_code(data, scan_end) != 0xD9:
            return False
        return True
    except (ValueError, EOFError):
        return False
    


