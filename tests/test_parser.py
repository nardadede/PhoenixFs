import pytest

from src.phoenixFs.jpeg.parser import (
    BaselineJpegInfo,
    find_scan_end,
    get_segment_end,
    iter_header_segments,
    parse_baseline_jpeg,
    read_dht_table_ids,
    read_dqt_table_ids,
    read_marker_code,
    read_segment_length,
    read_segment_payload,
    read_sof0_component_ids,
    read_sof0_dimensions,
    read_sof0_quantization_table_ids,
    read_sos_component_ids,
    read_sos_huffman_table_ids,
    read_sos_scan_start,
    validate_baseline_jpeg_structure,
)


def _build_baseline_jpeg_info():
    return BaselineJpegInfo(
        soi_offset=10,
        sof0_offset=30,
        sos_offset=80,
        scan_start=94,
        eoi_offset=250,
        width=1920,
        height=1080,
        component_ids=(1, 2, 3),
        defined_dqt_ids=frozenset({0, 1}),
        referenced_dqt_ids=frozenset({0, 1}),
        defined_dht_ids=frozenset({(0, 0), (1, 0), (0, 1), (1, 1)}),
        referenced_dht_ids=frozenset(
            {(0, 0), (1, 0), (0, 1), (1, 1)}
        ),
    )


def test_baseline_jpeg_info_exposes_derived_boundaries():
    jpeg_info = _build_baseline_jpeg_info()

    assert jpeg_info.scan_end == 250
    assert jpeg_info.jpeg_end_exclusive == 252


def test_baseline_jpeg_info_is_immutable():
    jpeg_info = _build_baseline_jpeg_info()

    with pytest.raises((AttributeError, TypeError)):
        jpeg_info.width = 640


def _build_dqt(table_ids=(0, 1), table_value=1):
    payload = b"".join(
        bytes([table_id]) + bytes([table_value]) * 64
        for table_id in table_ids
    )
    segment_length = len(payload) + 2
    return (
        bytes.fromhex("FF DB")
        + segment_length.to_bytes(2, byteorder="big")
        + payload
    )


def _build_dht(table_ids=((0, 0), (1, 0), (0, 1), (1, 1))):
    tables = []
    for table_class, table_id in table_ids:
        table_info = bytes([(table_class << 4) | table_id])
        code_counts = bytes([1]) + bytes(15)
        symbols = bytes([0])
        tables.append(table_info + code_counts + symbols)

    payload = b"".join(tables)
    segment_length = len(payload) + 2
    return (
        bytes.fromhex("FF C4")
        + segment_length.to_bytes(2, byteorder="big")
        + payload
    )


def _build_single_symbol_dht(table_class, table_id, symbol):
    table_info = bytes([(table_class << 4) | table_id])
    code_counts = bytes([1]) + bytes(15)
    payload = table_info + code_counts + bytes([symbol])
    segment_length = len(payload) + 2
    return (
        bytes.fromhex("FF C4")
        + segment_length.to_bytes(2, byteorder="big")
        + payload
    )


def _build_sof0(
    width=1920,
    height=1080,
    sample_precision=8,
    component_count=3,
    components=bytes.fromhex("01 22 00 02 11 01 03 11 01"),
):
    payload = (
        bytes([sample_precision])
        + height.to_bytes(2, byteorder="big")
        + width.to_bytes(2, byteorder="big")
        + bytes([component_count])
        + components
    )
    segment_length = len(payload) + 2
    return (
        bytes.fromhex("FF C0")
        + segment_length.to_bytes(2, byteorder="big")
        + payload
    )


def _build_sos(
    scan_component_count=3,
    component_selectors=bytes.fromhex("01 00 02 11 03 11"),
    scan_parameters=bytes.fromhex("00 3F 00"),
):
    payload = (
        bytes([scan_component_count])
        + component_selectors
        + scan_parameters
    )
    segment_length = len(payload) + 2
    return (
        bytes.fromhex("FF DA")
        + segment_length.to_bytes(2, byteorder="big")
        + payload
    )


def _build_baseline_jpeg(
    dqt=None,
    dht=None,
    sof0=None,
    sos=None,
    scan_data=bytes.fromhex("11 22 33"),
    end_marker=bytes.fromhex("FF D9"),
    extra_header_segments=b"",
):
    if dqt is None:
        dqt = _build_dqt()
    if dht is None:
        dht = _build_dht()
    if sof0 is None:
        sof0 = _build_sof0()
    if sos is None:
        sos = _build_sos()

    return (
        bytes.fromhex("FF D8")
        + bytes.fromhex("FF E0 00 02")
        + dqt
        + sof0
        + extra_header_segments
        + dht
        + sos
        + scan_data
        + end_marker
    )


def test_read_dqt_table_ids_returns_all_defined_tables():
    assert read_dqt_table_ids(_build_dqt(table_ids=(0, 1)), 0) == {0, 1}


def test_read_dqt_table_ids_rejects_non_dqt_marker():
    with pytest.raises(ValueError, match="Marker is not a DQT segment"):
        read_dqt_table_ids(bytes.fromhex("FF C4"), 0)


def test_read_dqt_table_ids_rejects_empty_payload():
    with pytest.raises(ValueError, match="at least one table"):
        read_dqt_table_ids(bytes.fromhex("FF DB 00 02"), 0)


@pytest.mark.parametrize("table_info", [0x10, 0x04])
def test_read_dqt_table_ids_rejects_unsupported_table_info(table_info):
    segment = _build_dqt(table_ids=(0,))
    data = segment[:4] + bytes([table_info]) + segment[5:]

    with pytest.raises(ValueError):
        read_dqt_table_ids(data, 0)


def test_read_dqt_table_ids_rejects_incomplete_table_data():
    data = bytes.fromhex("FF DB 00 04 00 01")

    with pytest.raises(ValueError, match="table data is incomplete"):
        read_dqt_table_ids(data, 0)


def test_read_dqt_table_ids_rejects_zero_table_value():
    data = _build_dqt(table_ids=(0,), table_value=0)

    with pytest.raises(ValueError, match="greater than zero"):
        read_dqt_table_ids(data, 0)


def test_read_dht_table_ids_returns_all_defined_tables():
    expected = {(0, 0), (1, 0), (0, 1), (1, 1)}

    assert read_dht_table_ids(_build_dht(), 0) == expected


def test_read_dht_table_ids_rejects_non_dht_marker():
    with pytest.raises(ValueError, match="Marker is not a DHT segment"):
        read_dht_table_ids(bytes.fromhex("FF DB"), 0)


def test_read_dht_table_ids_rejects_empty_payload():
    with pytest.raises(ValueError, match="at least one table"):
        read_dht_table_ids(bytes.fromhex("FF C4 00 02"), 0)


@pytest.mark.parametrize("table_ids", [((2, 0),), ((0, 4),)])
def test_read_dht_table_ids_rejects_invalid_table_info(table_ids):
    with pytest.raises(ValueError):
        read_dht_table_ids(_build_dht(table_ids=table_ids), 0)


def test_read_dht_table_ids_rejects_incomplete_counts():
    data = bytes.fromhex("FF C4 00 08 00 01 00 00 00 00")

    with pytest.raises(ValueError, match="counts are incomplete"):
        read_dht_table_ids(data, 0)


def test_read_dht_table_ids_rejects_table_without_symbols():
    payload = bytes([0]) + bytes(16)
    data = bytes.fromhex("FF C4 00 13") + payload

    with pytest.raises(ValueError, match="at least one symbol"):
        read_dht_table_ids(data, 0)


def test_read_dht_table_ids_rejects_more_than_256_symbols():
    payload = bytes([0, 255, 2]) + bytes(14)
    segment_length = len(payload) + 2
    data = (
        bytes.fromhex("FF C4")
        + segment_length.to_bytes(2, byteorder="big")
        + payload
    )

    with pytest.raises(ValueError, match="too many symbols"):
        read_dht_table_ids(data, 0)


def test_read_dht_table_ids_rejects_incomplete_symbols():
    payload = bytes([0, 2]) + bytes(15) + bytes([0])
    data = bytes.fromhex("FF C4 00 14") + payload

    with pytest.raises(ValueError, match="symbol data is incomplete"):
        read_dht_table_ids(data, 0)


def test_read_dht_table_ids_rejects_oversubscribed_codes():
    payload = bytes([0, 3]) + bytes(15) + bytes([0, 1, 2])
    segment_length = len(payload) + 2
    data = (
        bytes.fromhex("FF C4")
        + segment_length.to_bytes(2, byteorder="big")
        + payload
    )

    with pytest.raises(ValueError, match="oversubscribed"):
        read_dht_table_ids(data, 0)


def test_read_dht_table_ids_rejects_invalid_baseline_dc_symbol():
    data = _build_single_symbol_dht(
        table_class=0,
        table_id=0,
        symbol=12,
    )

    with pytest.raises(ValueError, match="DC Huffman symbols"):
        read_dht_table_ids(data, 0)


@pytest.mark.parametrize("symbol", [0x0B, 0x10, 0x50])
def test_read_dht_table_ids_rejects_invalid_baseline_ac_symbol(symbol):
    data = _build_single_symbol_dht(
        table_class=1,
        table_id=0,
        symbol=symbol,
    )

    with pytest.raises(ValueError, match="AC Huffman symbol"):
        read_dht_table_ids(data, 0)


@pytest.mark.parametrize("symbol", [0x00, 0x01, 0xA5, 0xF0])
def test_read_dht_table_ids_accepts_valid_baseline_ac_symbol(symbol):
    data = _build_single_symbol_dht(
        table_class=1,
        table_id=0,
        symbol=symbol,
    )

    assert read_dht_table_ids(data, 0) == {(1, 0)}


def test_read_marker_code_returns_second_marker_byte():
    assert read_marker_code(bytes.fromhex("FF C0"), 0) == 0xC0


def test_read_marker_code_works_at_nonzero_offset():
    data = bytes.fromhex("AA BB FF DB 00 43")

    assert read_marker_code(data, 2) == 0xDB


@pytest.mark.parametrize("marker_code", [0xD8, 0xD9])
def test_read_marker_code_accepts_marker_without_length(marker_code):
    assert read_marker_code(bytes([0xFF, marker_code]), 0) == marker_code


def test_read_marker_code_rejects_negative_offset():
    with pytest.raises(ValueError, match="non-negative"):
        read_marker_code(bytes.fromhex("FF C0"), -1)


@pytest.mark.parametrize(
    ("data", "marker_offset"),
    [(b"", 0), (bytes.fromhex("FF"), 0), (bytes.fromhex("AA FF"), 1)],
)
def test_read_marker_code_rejects_incomplete_marker(data, marker_offset):
    with pytest.raises(EOFError, match="Incomplete JPEG marker"):
        read_marker_code(data, marker_offset)


def test_read_marker_code_rejects_missing_ff_prefix():
    with pytest.raises(ValueError, match="Marker must start with 0xFF"):
        read_marker_code(bytes.fromhex("00 C0"), 0)


@pytest.mark.parametrize("marker_code", [0x00, 0xFF])
def test_read_marker_code_rejects_invalid_code(marker_code):
    with pytest.raises(ValueError, match="Invalid JPEG marker code"):
        read_marker_code(bytes([0xFF, marker_code]), 0)


def test_read_segment_length_reads_big_endian_value():
    data = bytes.fromhex("FF E1 00 04 11 22")

    assert read_segment_length(data, 0) == 4


def test_read_segment_length_works_at_nonzero_offset():
    data = bytes.fromhex("AA BB FF DB 00 43")

    assert read_segment_length(data, 2) == 67


def test_read_segment_length_does_not_require_segment_payload():
    data = bytes.fromhex("FF DB 00 43")

    assert read_segment_length(data, 0) == 67


def test_read_segment_length_accepts_minimum_length():
    data = bytes.fromhex("FF E0 00 02")

    assert read_segment_length(data, 0) == 2


def test_read_segment_length_rejects_negative_offset():
    with pytest.raises(ValueError, match="non-negative"):
        read_segment_length(bytes.fromhex("FF E0 00 02"), -1)


@pytest.mark.parametrize("data", [b"", bytes.fromhex("FF")])
def test_read_segment_length_rejects_incomplete_marker(data):
    with pytest.raises(EOFError, match="Incomplete JPEG marker"):
        read_segment_length(data, 0)


@pytest.mark.parametrize(
    "data",
    [bytes.fromhex("FF E1"), bytes.fromhex("FF E1 00")],
)
def test_read_segment_length_rejects_incomplete_length_field(data):
    with pytest.raises(EOFError, match="Incomplete segment length field"):
        read_segment_length(data, 0)


def test_read_segment_length_rejects_offset_without_ff_prefix():
    data = bytes.fromhex("00 E1 00 04")

    with pytest.raises(ValueError, match="must start with 0xFF"):
        read_segment_length(data, 0)


@pytest.mark.parametrize("marker_code", [0x00, 0xFF])
def test_read_segment_length_rejects_invalid_marker_code(marker_code):
    data = bytes([0xFF, marker_code, 0x00, 0x02])

    with pytest.raises(ValueError, match="Invalid JPEG marker code"):
        read_segment_length(data, 0)


@pytest.mark.parametrize("marker_code", [0x01, *range(0xD0, 0xDA)])
def test_read_segment_length_rejects_markers_without_length(marker_code):
    data = bytes([0xFF, marker_code, 0x00, 0x02])

    with pytest.raises(ValueError, match="has no length field"):
        read_segment_length(data, 0)


@pytest.mark.parametrize("segment_length", [0, 1])
def test_read_segment_length_rejects_length_below_two(segment_length):
    data = bytes([0xFF, 0xE0, 0x00, segment_length])

    with pytest.raises(ValueError, match="cannot be less than 2"):
        read_segment_length(data, 0)


def test_get_segment_end_returns_exclusive_end_position():
    data = bytes.fromhex("FF E1 00 04 11 22")

    assert get_segment_end(data, 0) == 6


def test_get_segment_end_works_at_nonzero_offset():
    data = bytes.fromhex("AA BB FF E1 00 04 11 22 CC")

    assert get_segment_end(data, 2) == 8


def test_get_segment_end_accepts_end_equal_to_data_length():
    data = bytes.fromhex("FF E0 00 02")

    assert get_segment_end(data, 0) == len(data)


def test_get_segment_end_stops_before_unrelated_trailing_data():
    data = bytes.fromhex("FF E1 00 04 11 22 AA BB")

    assert get_segment_end(data, 0) == 6


def test_get_segment_end_rejects_incomplete_segment():
    data = bytes.fromhex("FF DB 00 43")

    with pytest.raises(EOFError, match="JPEG segment is incomplete"):
        get_segment_end(data, 0)


def test_get_segment_end_propagates_invalid_marker_error():
    data = bytes.fromhex("00 E1 00 02")

    with pytest.raises(ValueError, match="must start with 0xFF"):
        get_segment_end(data, 0)


def test_read_segment_payload_returns_payload_bytes():
    data = bytes.fromhex("FF E1 00 04 11 22")

    assert read_segment_payload(data, 0) == bytes.fromhex("11 22")


def test_read_segment_payload_works_at_nonzero_offset():
    data = bytes.fromhex("AA BB FF E1 00 04 11 22")

    assert read_segment_payload(data, 2) == bytes.fromhex("11 22")


def test_read_segment_payload_accepts_empty_payload():
    data = bytes.fromhex("FF E0 00 02")

    assert read_segment_payload(data, 0) == b""


def test_read_segment_payload_excludes_trailing_data():
    data = bytes.fromhex("FF E1 00 04 11 22 AA BB")

    assert read_segment_payload(data, 0) == bytes.fromhex("11 22")


def test_read_segment_payload_rejects_incomplete_segment():
    data = bytes.fromhex("FF E1 00 04 11")

    with pytest.raises(EOFError, match="JPEG segment is incomplete"):
        read_segment_payload(data, 0)


def test_read_sof0_dimensions_returns_width_and_height():
    data = _build_sof0(width=1920, height=1080)

    assert read_sof0_dimensions(data, 0) == (1920, 1080)


def test_read_sof0_dimensions_works_at_nonzero_offset():
    prefix = bytes.fromhex("AA BB")
    data = prefix + _build_sof0(width=640, height=480)

    assert read_sof0_dimensions(data, len(prefix)) == (640, 480)


def test_read_sof0_dimensions_accepts_one_component():
    data = _build_sof0(
        width=32,
        height=16,
        component_count=1,
        components=bytes.fromhex("01 11 00"),
    )

    assert read_sof0_dimensions(data, 0) == (32, 16)


def test_read_sof0_dimensions_rejects_non_sof0_marker():
    sof0 = _build_sof0()
    data = bytes.fromhex("FF C2") + sof0[2:]

    with pytest.raises(ValueError, match="not a SOF0"):
        read_sof0_dimensions(data, 0)


def test_read_sof0_dimensions_rejects_short_payload():
    data = bytes.fromhex("FF C0 00 07 08 00 10 00 20")

    with pytest.raises(ValueError, match="payload is too short"):
        read_sof0_dimensions(data, 0)


def test_read_sof0_dimensions_rejects_non_eight_bit_precision():
    data = _build_sof0(sample_precision=12)

    with pytest.raises(ValueError, match="Only 8-bit"):
        read_sof0_dimensions(data, 0)


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 1080), (1920, 0)],
)
def test_read_sof0_dimensions_rejects_zero_dimension(width, height):
    data = _build_sof0(width=width, height=height)

    with pytest.raises(ValueError, match="Invalid image dimensions"):
        read_sof0_dimensions(data, 0)


def test_read_sof0_dimensions_rejects_zero_components():
    data = _build_sof0(component_count=0, components=b"")

    with pytest.raises(ValueError, match="at least one component"):
        read_sof0_dimensions(data, 0)


def test_read_sof0_dimensions_rejects_component_length_mismatch():
    data = _build_sof0(
        component_count=3,
        components=bytes.fromhex("01 22 00"),
    )

    with pytest.raises(ValueError, match="does not match component count"):
        read_sof0_dimensions(data, 0)


@pytest.mark.parametrize(
    "components",
    [
        bytes.fromhex("01 02 00 02 11 01 03 11 01"),
        bytes.fromhex("01 22 00 02 20 01 03 11 01"),
        bytes.fromhex("01 22 00 02 11 01 03 00 01"),
    ],
)
def test_read_sof0_dimensions_rejects_zero_sampling_factor(components):
    data = _build_sof0(components=components)

    with pytest.raises(ValueError, match="sampling factors must be nonzero"):
        read_sof0_dimensions(data, 0)


def test_read_sof0_dimensions_rejects_incomplete_segment():
    data = _build_sof0()[:-1]

    with pytest.raises(EOFError, match="JPEG segment is incomplete"):
        read_sof0_dimensions(data, 0)


def test_read_sof0_component_ids_returns_frame_order():
    assert read_sof0_component_ids(_build_sof0(), 0) == (1, 2, 3)


def test_read_sof0_component_ids_accepts_custom_identifiers():
    data = _build_sof0(
        component_count=2,
        components=bytes.fromhex("07 22 00 09 11 01"),
    )

    assert read_sof0_component_ids(data, 0) == (7, 9)


def test_read_sof0_component_ids_rejects_duplicates():
    data = _build_sof0(
        component_count=3,
        components=bytes.fromhex("01 22 00 01 11 01 03 11 01"),
    )

    with pytest.raises(ValueError, match="identifiers must be unique"):
        read_sof0_component_ids(data, 0)


def test_read_sof0_quantization_table_ids_returns_referenced_tables():
    assert read_sof0_quantization_table_ids(_build_sof0(), 0) == {0, 1}


def test_read_sof0_quantization_table_ids_collapses_duplicate_references():
    data = _build_sof0(
        components=bytes.fromhex("01 22 00 02 11 00 03 11 00"),
    )

    assert read_sof0_quantization_table_ids(data, 0) == {0}


def test_read_sof0_quantization_table_ids_rejects_invalid_table_id():
    data = _build_sof0(
        component_count=1,
        components=bytes.fromhex("01 11 04"),
    )

    with pytest.raises(ValueError, match="must be between 0 and 3"):
        read_sof0_quantization_table_ids(data, 0)


def test_iter_header_segments_yields_segments_through_sos():
    data = bytes.fromhex(
        "FF D8 "
        "FF E0 00 02 "
        "FF DB 00 02 "
        "FF C0 00 02 "
        "FF C4 00 02 "
        "FF DA 00 02 "
        "11 22 33"
    )

    assert list(iter_header_segments(data, 0)) == [
        (2, 0xE0),
        (6, 0xDB),
        (10, 0xC0),
        (14, 0xC4),
        (18, 0xDA),
    ]


def test_iter_header_segments_works_at_nonzero_soi_offset():
    data = bytes.fromhex("AA BB FF D8 FF E0 00 02 FF DA")

    assert list(iter_header_segments(data, 2)) == [
        (4, 0xE0),
        (8, 0xDA),
    ]


def test_iter_header_segments_skips_marker_bytes_inside_payload():
    data = bytes.fromhex(
        "FF D8 "
        "FF E0 00 06 AA FF C0 BB "
        "FF DA"
    )

    assert list(iter_header_segments(data, 0)) == [
        (2, 0xE0),
        (10, 0xDA),
    ]


def test_iter_header_segments_yields_sos_once_and_ignores_scan_data():
    data = bytes.fromhex("FF D8 FF DA 11 22 33 FF D9")

    assert list(iter_header_segments(data, 0)) == [(2, 0xDA)]


def test_iter_header_segments_rejects_missing_soi():
    data = bytes.fromhex("FF E0 00 02 FF DA")

    with pytest.raises(ValueError, match="Expected SOI"):
        list(iter_header_segments(data, 0))


def test_iter_header_segments_rejects_eoi_before_sos():
    data = bytes.fromhex("FF D8 FF E0 00 02 FF D9")

    with pytest.raises(ValueError, match="EOI marker found before SOS"):
        list(iter_header_segments(data, 0))


def test_iter_header_segments_rejects_incomplete_next_marker():
    data = bytes.fromhex("FF D8 FF")

    with pytest.raises(EOFError, match="Incomplete JPEG marker"):
        list(iter_header_segments(data, 0))


def test_iter_header_segments_rejects_incomplete_header_segment():
    data = bytes.fromhex("FF D8 FF DB 00 43")

    with pytest.raises(EOFError, match="JPEG segment is incomplete"):
        list(iter_header_segments(data, 0))


def test_read_sos_scan_start_returns_position_after_sos():
    data = _build_sos() + bytes.fromhex("11 22 33")

    assert read_sos_scan_start(data, 0) == 14


def test_read_sos_scan_start_accepts_one_component():
    data = _build_sos(
        scan_component_count=1,
        component_selectors=bytes.fromhex("01 00"),
    )

    assert read_sos_scan_start(data, 0) == 10


def test_read_sos_scan_start_works_at_nonzero_offset():
    prefix = bytes.fromhex("AA BB")
    data = prefix + _build_sos()

    assert read_sos_scan_start(data, len(prefix)) == 16


def test_read_sos_scan_start_rejects_non_sos_marker():
    sos = _build_sos()
    data = bytes.fromhex("FF C0") + sos[2:]

    with pytest.raises(ValueError, match="not a SOS segment"):
        read_sos_scan_start(data, 0)


def test_read_sos_scan_start_rejects_short_payload():
    data = bytes.fromhex("FF DA 00 07 01 01 00 00 3F")

    with pytest.raises(ValueError, match="payload is too short"):
        read_sos_scan_start(data, 0)


def test_read_sos_scan_start_rejects_zero_components():
    data = _build_sos(
        scan_component_count=0,
        component_selectors=bytes.fromhex("00 00"),
    )

    with pytest.raises(ValueError, match="at least one scan component"):
        read_sos_scan_start(data, 0)


def test_read_sos_scan_start_rejects_component_length_mismatch():
    data = _build_sos(
        scan_component_count=3,
        component_selectors=bytes.fromhex("01 00"),
    )

    with pytest.raises(ValueError, match="does not match component count"):
        read_sos_scan_start(data, 0)


@pytest.mark.parametrize(
    "scan_parameters",
    [
        bytes.fromhex("01 3F 00"),
        bytes.fromhex("00 3E 00"),
        bytes.fromhex("00 3F 10"),
    ],
)
def test_read_sos_scan_start_rejects_non_baseline_parameters(
    scan_parameters,
):
    data = _build_sos(scan_parameters=scan_parameters)

    with pytest.raises(ValueError, match="Only baseline sequential"):
        read_sos_scan_start(data, 0)


def test_read_sos_scan_start_rejects_incomplete_segment():
    data = _build_sos()[:-1]

    with pytest.raises(EOFError, match="JPEG segment is incomplete"):
        read_sos_scan_start(data, 0)


def test_read_sos_component_ids_returns_scan_order():
    assert read_sos_component_ids(_build_sos(), 0) == (1, 2, 3)


def test_read_sos_component_ids_accepts_reordered_identifiers():
    data = _build_sos(
        component_selectors=bytes.fromhex("03 11 01 00 02 11"),
    )

    assert read_sos_component_ids(data, 0) == (3, 1, 2)


def test_read_sos_component_ids_rejects_duplicates():
    data = _build_sos(
        component_selectors=bytes.fromhex("01 00 01 11 03 11"),
    )

    with pytest.raises(ValueError, match="selectors must be unique"):
        read_sos_component_ids(data, 0)


def test_read_sos_huffman_table_ids_returns_referenced_tables():
    expected = {(0, 0), (1, 0), (0, 1), (1, 1)}

    assert read_sos_huffman_table_ids(_build_sos(), 0) == expected


def test_read_sos_huffman_table_ids_collapses_duplicate_references():
    data = _build_sos(
        component_selectors=bytes.fromhex("01 00 02 00 03 00"),
    )

    assert read_sos_huffman_table_ids(data, 0) == {(0, 0), (1, 0)}


@pytest.mark.parametrize("table_selector", [0x40, 0x04])
def test_read_sos_huffman_table_ids_rejects_invalid_table_id(
    table_selector,
):
    data = _build_sos(
        scan_component_count=1,
        component_selectors=bytes([1, table_selector]),
    )

    with pytest.raises(ValueError, match="must be between 0 and 3"):
        read_sos_huffman_table_ids(data, 0)


def test_find_scan_end_returns_eoi_marker_offset():
    data = bytes.fromhex("11 22 33 FF D9")

    assert find_scan_end(data, 0) == 3


def test_find_scan_end_works_at_nonzero_scan_start():
    data = bytes.fromhex("AA FF D9 11 22 FF D9")

    assert find_scan_end(data, 3) == 5


def test_find_scan_end_accepts_marker_immediately_at_scan_start():
    data = bytes.fromhex("FF D9")

    assert find_scan_end(data, 0) == 0


def test_find_scan_end_skips_stuffed_ff_byte():
    data = bytes.fromhex("11 FF 00 22 FF D9")

    assert find_scan_end(data, 0) == 4


@pytest.mark.parametrize("restart_code", range(0xD0, 0xD8))
def test_find_scan_end_skips_restart_markers(restart_code):
    data = bytes([0x11, 0xFF, restart_code, 0x22, 0xFF, 0xD9])

    assert find_scan_end(data, 0) == 4


@pytest.mark.parametrize("marker_code", [0xD8, 0xD9, 0xC4])
def test_find_scan_end_does_not_skip_real_marker(marker_code):
    data = bytes([0x11, 0xFF, marker_code])

    assert find_scan_end(data, 0) == 1


def test_find_scan_end_skips_fill_bytes_but_returns_final_ff():
    data = bytes.fromhex("11 FF FF FF D9")

    assert find_scan_end(data, 0) == 3


@pytest.mark.parametrize("scan_start", [-1, 5])
def test_find_scan_end_rejects_out_of_bounds_start(scan_start):
    data = bytes.fromhex("11 22 FF D9")

    with pytest.raises(ValueError, match="Scan start is out of bounds"):
        find_scan_end(data, scan_start)


def test_find_scan_end_rejects_incomplete_marker_at_end():
    data = bytes.fromhex("11 22 FF")

    with pytest.raises(EOFError, match="Incomplete marker"):
        find_scan_end(data, 0)


@pytest.mark.parametrize(
    ("data", "scan_start"),
    [(bytes.fromhex("11 22 33"), 0), (b"", 0), (bytes.fromhex("FF 00"), 0)],
)
def test_find_scan_end_rejects_scan_without_following_marker(
    data,
    scan_start,
):
    with pytest.raises(EOFError, match="scan end marker was not found"):
        find_scan_end(data, scan_start)


def test_validate_baseline_jpeg_structure_accepts_valid_structure():
    data = _build_baseline_jpeg()

    assert validate_baseline_jpeg_structure(data, 0) is True


def test_parse_baseline_jpeg_returns_validated_metadata_and_boundaries():
    data = _build_baseline_jpeg()
    sof0_offset = data.index(bytes.fromhex("FF C0"))
    sos_offset = data.index(bytes.fromhex("FF DA"))

    jpeg_info = parse_baseline_jpeg(data, 0)

    assert jpeg_info.soi_offset == 0
    assert jpeg_info.sof0_offset == sof0_offset
    assert jpeg_info.sos_offset == sos_offset
    assert jpeg_info.scan_start == get_segment_end(data, sos_offset)
    assert jpeg_info.scan_end == len(data) - 2
    assert jpeg_info.eoi_offset == len(data) - 2
    assert jpeg_info.jpeg_end_exclusive == len(data)
    assert (jpeg_info.width, jpeg_info.height) == (1920, 1080)
    assert jpeg_info.component_ids == (1, 2, 3)
    assert jpeg_info.defined_dqt_ids == frozenset({0, 1})
    assert jpeg_info.referenced_dqt_ids == frozenset({0, 1})
    assert jpeg_info.defined_dht_ids == frozenset(
        {(0, 0), (1, 0), (0, 1), (1, 1)}
    )
    assert jpeg_info.referenced_dht_ids == jpeg_info.defined_dht_ids


def test_parse_baseline_jpeg_preserves_absolute_offsets():
    prefix = bytes.fromhex("AA BB CC")
    data = prefix + _build_baseline_jpeg()

    jpeg_info = parse_baseline_jpeg(data, len(prefix))

    assert jpeg_info.soi_offset == len(prefix)
    assert jpeg_info.sof0_offset == data.index(bytes.fromhex("FF C0"))
    assert jpeg_info.sos_offset == data.index(bytes.fromhex("FF DA"))
    assert jpeg_info.jpeg_end_exclusive == len(data)


def test_parse_baseline_jpeg_raises_value_error_for_invalid_structure():
    data = _build_baseline_jpeg(dqt=_build_dqt(table_ids=(0,)))

    with pytest.raises(ValueError, match="undefined DQT"):
        parse_baseline_jpeg(data, 0)


def test_parse_baseline_jpeg_raises_eof_error_for_truncated_data():
    data = _build_baseline_jpeg(end_marker=b"")

    with pytest.raises(EOFError, match="scan end marker was not found"):
        parse_baseline_jpeg(data, 0)


def test_validate_baseline_jpeg_structure_works_at_nonzero_soi_offset():
    prefix = bytes.fromhex("AA BB CC")
    data = prefix + _build_baseline_jpeg()

    assert validate_baseline_jpeg_structure(data, len(prefix)) is True


def test_validate_baseline_jpeg_structure_accepts_scan_escapes():
    scan_data = bytes.fromhex(
        "11 FF 00 22 FF D0 33 FF D7 44 FF"
    )
    data = _build_baseline_jpeg(scan_data=scan_data)

    assert validate_baseline_jpeg_structure(data, 0) is True


@pytest.mark.parametrize("soi_offset", [-1, 1, 10_000])
def test_validate_baseline_jpeg_structure_rejects_invalid_soi_offset(
    soi_offset,
):
    data = _build_baseline_jpeg()

    assert validate_baseline_jpeg_structure(data, soi_offset) is False


def test_validate_baseline_jpeg_structure_rejects_missing_sof0():
    data = _build_baseline_jpeg(sof0=bytes.fromhex("FF E1 00 02"))

    assert validate_baseline_jpeg_structure(data, 0) is False


@pytest.mark.parametrize(
    ("dqt", "dht"),
    [
        (b"", _build_dht()),
        (_build_dqt(), b""),
        (bytes.fromhex("FF DB 00 02"), _build_dht()),
        (_build_dqt(), bytes.fromhex("FF C4 00 02")),
    ],
)
def test_validate_baseline_jpeg_structure_rejects_missing_or_empty_tables(
    dqt,
    dht,
):
    data = _build_baseline_jpeg(dqt=dqt, dht=dht)

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_undefined_dqt_reference():
    data = _build_baseline_jpeg(dqt=_build_dqt(table_ids=(0,)))

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_undefined_dht_reference():
    data = _build_baseline_jpeg(
        dht=_build_dht(table_ids=((0, 0), (1, 0))),
    )

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_duplicate_sof0():
    data = _build_baseline_jpeg(
        extra_header_segments=_build_sof0(width=640, height=480),
    )

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_progressive_frame():
    progressive = bytes.fromhex("FF C2") + _build_sof0()[2:]
    data = _build_baseline_jpeg(extra_header_segments=progressive)

    assert validate_baseline_jpeg_structure(data, 0) is False


@pytest.mark.parametrize(
    "sof_code",
    [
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
    ],
)
def test_validate_baseline_jpeg_structure_rejects_unsupported_sof(
    sof_code,
):
    unsupported_sof = bytes([0xFF, sof_code]) + _build_sof0()[2:]
    data = _build_baseline_jpeg(
        extra_header_segments=unsupported_sof,
    )

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_component_count_mismatch():
    sos = _build_sos(
        scan_component_count=1,
        component_selectors=bytes.fromhex("01 00"),
    )
    data = _build_baseline_jpeg(sos=sos)

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_component_id_mismatch():
    sos = _build_sos(
        component_selectors=bytes.fromhex("01 00 02 11 04 11"),
    )
    data = _build_baseline_jpeg(sos=sos)

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_duplicate_scan_component():
    sos = _build_sos(
        component_selectors=bytes.fromhex("01 00 01 11 03 11"),
    )
    data = _build_baseline_jpeg(sos=sos)

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_accepts_reordered_components():
    sos = _build_sos(
        component_selectors=bytes.fromhex("03 11 01 00 02 11"),
    )
    data = _build_baseline_jpeg(sos=sos)

    assert validate_baseline_jpeg_structure(data, 0) is True


def test_validate_baseline_jpeg_structure_rejects_invalid_sof0():
    data = _build_baseline_jpeg(sof0=_build_sof0(width=0))

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_eoi_before_sos():
    data = (
        bytes.fromhex("FF D8")
        + _build_sof0()
        + bytes.fromhex("FF D9")
    )

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_invalid_sos():
    invalid_sos = _build_sos(
        scan_parameters=bytes.fromhex("01 3F 00"),
    )
    data = _build_baseline_jpeg(sos=invalid_sos)

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_second_scan():
    data = _build_baseline_jpeg(end_marker=bytes.fromhex("FF DA"))

    assert validate_baseline_jpeg_structure(data, 0) is False


@pytest.mark.parametrize(
    "end_marker",
    [b"", bytes.fromhex("FF")],
)
def test_validate_baseline_jpeg_structure_rejects_missing_eoi(end_marker):
    data = _build_baseline_jpeg(end_marker=end_marker)

    assert validate_baseline_jpeg_structure(data, 0) is False


def test_validate_baseline_jpeg_structure_rejects_incomplete_header():
    data = bytes.fromhex("FF D8 FF DB 00 43")

    assert validate_baseline_jpeg_structure(data, 0) is False
