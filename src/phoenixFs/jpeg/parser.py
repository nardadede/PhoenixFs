from collections.abc import Iterator
from dataclasses import dataclass


SOF_MARKER_CODES = frozenset(
    {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
)


@dataclass(frozen=True, slots=True)
class BaselineJpegInfo:
    """
    Store validated metadata and byte boundaries for a baseline single-scan JPEG.

    :param soi_offset: Index where the FF D8 SOI marker begins.
    :param sof0_offset: Index where the FF C0 SOF0 marker begins.
    :param sos_offset: Index where the FF DA SOS marker begins.
    :param scan_start: Index of the first entropy-coded scan byte.
    :param eoi_offset: Index where the FF D9 EOI marker begins.
    :param width: Image width in pixels.
    :param height: Image height in pixels.
    :param component_ids: SOF0 component identifiers in frame order.
    :param defined_dqt_ids: Quantization table identifiers defined by DQT.
    :param referenced_dqt_ids: Quantization table identifiers used by SOF0.
    :param defined_dht_ids: Huffman table class and ID pairs defined by DHT.
    :param referenced_dht_ids: Huffman table class and ID pairs used by SOS.
    """

    soi_offset: int
    sof0_offset: int
    sos_offset: int
    scan_start: int
    eoi_offset: int
    width: int
    height: int
    component_ids: tuple[int, ...]
    defined_dqt_ids: frozenset[int]
    referenced_dqt_ids: frozenset[int]
    defined_dht_ids: frozenset[tuple[int, int]]
    referenced_dht_ids: frozenset[tuple[int, int]]

    @property
    def scan_end(self) -> int:
        """Return the exclusive end of the entropy-coded scan data."""
        return self.eoi_offset

    @property
    def jpeg_end_exclusive(self) -> int:
        """Return the first index after the two-byte EOI marker."""
        return self.eoi_offset + 2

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


def read_dqt_table_ids(
    data: bytes,
    marker_offset: int,
) -> set[int]:
    """
    Read and validate 8-bit quantization tables from a DQT segment.

    :param data: Bytes containing the complete DQT segment.
    :param marker_offset: Index where the FF DB DQT marker begins.
    :return: Quantization table identifiers defined by the segment.
    :raises ValueError: If the marker or DQT payload is invalid.
    :raises EOFError: If the complete DQT segment is unavailable.
    """
    marker_code = read_marker_code(data, marker_offset)
    if marker_code != 0xDB:
        raise ValueError("Marker is not a DQT segment")

    payload = read_segment_payload(data, marker_offset)
    if not payload:
        raise ValueError("DQT payload must define at least one table")

    table_ids: set[int] = set()
    payload_offset = 0

    while payload_offset < len(payload):
        table_info = payload[payload_offset]

        precision = table_info >> 4
        table_id = table_info & 0x0F

        payload_offset += 1

        if precision != 0:
            raise ValueError("Only 8-bit DQT tables are supported")
        if table_id > 3:
            raise ValueError("DQT table identifier must be between 0 and 3")

        table_end = payload_offset + 64
        if table_end > len(payload):
            raise ValueError("DQT table data is incomplete")

        table_values = payload[payload_offset:table_end]
        if 0 in table_values:
            raise ValueError("DQT table values must be greater than zero")

        table_ids.add(table_id)
        payload_offset = table_end

    return table_ids


def read_dht_table_ids(
    data: bytes,
    marker_offset: int,
) -> set[tuple[int, int]]:
    """
    Read and validate Huffman tables from a DHT segment.

    :param data: Bytes containing the complete DHT segment.
    :param marker_offset: Index where the FF C4 DHT marker begins.
    :return: Pairs containing (table_class, table_id).
    :raises ValueError: If the marker or DHT payload is invalid.
    :raises EOFError: If the complete DHT segment is unavailable.
    """
    marker_code = read_marker_code(data, marker_offset)
    if marker_code != 0xC4:
        raise ValueError("Marker is not a DHT segment")

    payload = read_segment_payload(data, marker_offset)
    if not payload:
        raise ValueError("DHT payload must define at least one table")

    table_ids: set[tuple[int, int]] = set()
    payload_offset = 0

    while payload_offset < len(payload):
        table_info = payload[payload_offset]
        payload_offset += 1

        table_class = table_info >> 4
        table_id = table_info & 0x0F

        if table_class not in (0, 1):
            raise ValueError("DHT table class must be DC or AC")
        if table_id > 3:
            raise ValueError("DHT table identifier must be between 0 and 3")

        counts_end = payload_offset + 16
        if counts_end > len(payload):
            raise ValueError("DHT code-length counts are incomplete")

        code_counts = payload[payload_offset:counts_end]
        symbol_count = sum(code_counts)
        if symbol_count == 0:
            raise ValueError("DHT table must contain at least one symbol")
        if symbol_count > 256:
            raise ValueError("DHT table contains too many symbols")

        available_codes = 1
        for code_count in code_counts:
            available_codes = available_codes * 2 - code_count
            if available_codes < 0:
                raise ValueError("DHT code lengths are oversubscribed")

        symbols_end = counts_end + symbol_count
        if symbols_end > len(payload):
            raise ValueError("DHT symbol data is incomplete")

        symbols = payload[counts_end:symbols_end]
        if table_class == 0:
            if any(symbol > 11 for symbol in symbols):
                raise ValueError(
                    "Baseline DC Huffman symbols must be between 0 and 11"
                )
        else:
            for symbol in symbols:
                run_length = symbol >> 4
                value_size = symbol & 0x0F
                is_special_zero = value_size == 0 and run_length in (0, 15)

                if not is_special_zero and not 1 <= value_size <= 10:
                    raise ValueError(
                        "Baseline AC Huffman symbol has an invalid run/size"
                    )

        table_ids.add((table_class, table_id))
        payload_offset = symbols_end

    return table_ids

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

    for component_index in range(component_count):
        component_start = 6 + component_index * 3
        sampling_factors = payload[component_start + 1]
        horizontal_sampling = sampling_factors >> 4
        vertical_sampling = sampling_factors & 0x0F

        if horizontal_sampling == 0 or vertical_sampling == 0:
            raise ValueError(
                "SOF0 horizontal and vertical sampling factors must be nonzero"
            )

    return width, height


def read_sof0_component_ids(
    data: bytes,
    marker_offset: int,
) -> tuple[int, ...]:
    """
    Read component identifiers from a baseline JPEG SOF0 segment.

    :param data: Bytes containing the complete SOF0 segment.
    :param marker_offset: Index where the FF C0 SOF0 marker begins.
    :return: Component identifiers in frame order.
    :raises ValueError: If SOF0 fields or component identifiers are invalid.
    :raises EOFError: If the complete SOF0 segment is unavailable.
    """
    read_sof0_dimensions(data, marker_offset)
    payload = read_segment_payload(data, marker_offset)
    component_count = payload[5]
    component_ids: list[int] = []

    for component_index in range(component_count):
        component_start = 6 + component_index * 3
        component_id = payload[component_start]
        if component_id in component_ids:
            raise ValueError("SOF0 component identifiers must be unique")
        component_ids.append(component_id)

    return tuple(component_ids)


def read_sof0_quantization_table_ids(
    data: bytes,
    marker_offset: int,
) -> set[int]:
    """
    Read quantization table identifiers referenced by a SOF0 segment.

    :param data: Bytes containing the complete SOF0 segment.
    :param marker_offset: Index where the FF C0 SOF0 marker begins.
    :return: Quantization table identifiers referenced by frame components.
    :raises ValueError: If SOF0 fields or table identifiers are invalid.
    :raises EOFError: If the complete SOF0 segment is unavailable.
    """
    read_sof0_dimensions(data, marker_offset)
    payload = read_segment_payload(data, marker_offset)
    component_count = payload[5]
    table_ids: set[int] = set()

    for component_index in range(component_count):
        component_start = 6 + component_index * 3
        table_id = payload[component_start + 2]
        if table_id > 3:
            raise ValueError(
                "SOF0 quantization table identifier must be between 0 and 3"
            )
        table_ids.add(table_id)

    return table_ids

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


def read_sos_component_ids(
    data: bytes,
    sos_offset: int,
) -> tuple[int, ...]:
    """
    Read component selectors from a baseline JPEG SOS segment.

    :param data: Bytes containing the complete SOS segment.
    :param sos_offset: Index where the FF DA SOS marker begins.
    :return: Component identifiers in scan order.
    :raises ValueError: If SOS fields or component identifiers are invalid.
    :raises EOFError: If the complete SOS segment is unavailable.
    """
    read_sos_scan_start(data, sos_offset)
    payload = read_segment_payload(data, sos_offset)
    component_count = payload[0]
    component_ids: list[int] = []

    for component_index in range(component_count):
        component_start = 1 + component_index * 2
        component_id = payload[component_start]
        if component_id in component_ids:
            raise ValueError("SOS component selectors must be unique")
        component_ids.append(component_id)

    return tuple(component_ids)


def read_sos_huffman_table_ids(
    data: bytes,
    sos_offset: int,
) -> set[tuple[int, int]]:
    """
    Read Huffman table identifiers referenced by a baseline SOS segment(AC or DC).

    :param data: Bytes containing the complete SOS segment.
    :param sos_offset: Index where the FF DA SOS marker begins.
    :return: Pairs containing referenced (table_class, table_id) values.
    :raises ValueError: If SOS fields or table identifiers are invalid.
    :raises EOFError: If the complete SOS segment is unavailable.
    """
    read_sos_scan_start(data, sos_offset)
    payload = read_segment_payload(data, sos_offset)
    component_count = payload[0]
    table_ids: set[tuple[int, int]] = set()

    for component_index in range(component_count):
        component_start = 1 + component_index * 2
        table_selector = payload[component_start + 1]
        dc_table_id = table_selector >> 4
        ac_table_id = table_selector & 0x0F

        if dc_table_id > 3 or ac_table_id > 3:
            raise ValueError(
                "SOS Huffman table identifiers must be between 0 and 3"
            )

        table_ids.add((0, dc_table_id))
        table_ids.add((1, ac_table_id))

    return table_ids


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


def parse_baseline_jpeg(
    data: bytes,
    soi_offset: int,
) -> BaselineJpegInfo:
    """
    Parse and validate a baseline sequential single-scan JPEG.

    :param data: Bytes containing JPEG data.
    :param soi_offset: Index where the expected FF D8 SOI marker begins.
    :return: Validated JPEG metadata and byte boundaries.
    :raises ValueError: If the JPEG structure is invalid or unsupported.
    :raises EOFError: If required JPEG data is incomplete.
    """
    sof0_offset: int | None = None
    sos_offset: int | None = None
    width: int | None = None
    height: int | None = None
    component_ids: tuple[int, ...] | None = None
    defined_dqt_ids: set[int] = set()
    referenced_dqt_ids: set[int] = set()
    defined_dht_ids: set[tuple[int, int]] = set()

    for marker_offset, marker_code in iter_header_segments(data, soi_offset):
        if marker_code == 0xDB:
            defined_dqt_ids.update(
                read_dqt_table_ids(data, marker_offset)
            )

        if marker_code == 0xC4:
            defined_dht_ids.update(
                read_dht_table_ids(data, marker_offset)
            )

        if marker_code == 0xC0:
            if sof0_offset is not None:
                raise ValueError("Baseline JPEG must contain one SOF0 segment")

            width, height = read_sof0_dimensions(data, marker_offset)
            component_ids = read_sof0_component_ids(data, marker_offset)
            referenced_dqt_ids.update(
                read_sof0_quantization_table_ids(data, marker_offset)
            )
            sof0_offset = marker_offset

        if marker_code in SOF_MARKER_CODES and marker_code != 0xC0:
            raise ValueError("Unsupported SOF marker for baseline JPEG")

        if marker_code == 0xDA:
            sos_offset = marker_offset

    if (
        sof0_offset is None
        or sos_offset is None
        or width is None
        or height is None
        or component_ids is None
    ):
        raise ValueError("Baseline JPEG must contain SOF0 and SOS segments")

    if not defined_dqt_ids:
        raise ValueError("Baseline JPEG must define a DQT table")
    if not referenced_dqt_ids.issubset(defined_dqt_ids):
        raise ValueError("SOF0 references an undefined DQT table")
    if not defined_dht_ids:
        raise ValueError("Baseline JPEG must define a DHT table")

    sos_component_ids = read_sos_component_ids(data, sos_offset)
    if (
        len(sos_component_ids) != len(component_ids)
        or set(sos_component_ids) != set(component_ids)
    ):
        raise ValueError("SOF0 and SOS component identifiers do not match")

    referenced_dht_ids = read_sos_huffman_table_ids(data, sos_offset)
    if not referenced_dht_ids.issubset(defined_dht_ids):
        raise ValueError("SOS references an undefined DHT table")

    scan_start = read_sos_scan_start(data, sos_offset)
    eoi_offset = find_scan_end(data, scan_start)
    if read_marker_code(data, eoi_offset) != 0xD9:
        raise ValueError("Baseline single-scan JPEG must end with EOI")

    return BaselineJpegInfo(
        soi_offset=soi_offset,
        sof0_offset=sof0_offset,
        sos_offset=sos_offset,
        scan_start=scan_start,
        eoi_offset=eoi_offset,
        width=width,
        height=height,
        component_ids=component_ids,
        defined_dqt_ids=frozenset(defined_dqt_ids),
        referenced_dqt_ids=frozenset(referenced_dqt_ids),
        defined_dht_ids=frozenset(defined_dht_ids),
        referenced_dht_ids=frozenset(referenced_dht_ids),
    )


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
    try:
        parse_baseline_jpeg(data, soi_offset)
    except (ValueError, EOFError):
        return False
    return True
