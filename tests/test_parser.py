import pytest

from src.phoenixFs.jpeg.parser import (
    get_segment_end,
    read_segment_length,
    read_segment_payload,
    read_sof0_dimensions,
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


def test_read_sof0_dimensions_rejects_incomplete_segment():
    data = _build_sof0()[:-1]

    with pytest.raises(EOFError, match="JPEG segment is incomplete"):
        read_sof0_dimensions(data, 0)
