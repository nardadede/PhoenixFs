import pytest

from src.phoenixFs.core.byte_source import (
    read_range,
    read_uint16_le,
    read_uint32_le,
)


def test_read_range_returns_requested_bytes(tmp_path):
    file_path = tmp_path / "test_file.txt"
    content = b"Hello, World!"
    file_path.write_bytes(content)

    offset = 7
    length = 5
    result = read_range(file_path, offset, length)

    assert result == content[offset:offset + length]


def test_read_range_rejects_negative_offset(tmp_path):
    file_path = tmp_path / "test_file.bin"
    file_path.write_bytes(b"ABC")

    with pytest.raises(ValueError):
        read_range(file_path, -1, 1)


def test_read_range_rejects_negative_length(tmp_path):
    file_path = tmp_path / "test_file.bin"
    file_path.write_bytes(b"ABC")

    with pytest.raises(ValueError):
        read_range(file_path, 0, -1)


def test_read_range_raises_eof_error_for_short_read(tmp_path):
    file_path = tmp_path / "test_file.bin"
    file_path.write_bytes(b"ABC")

    with pytest.raises(EOFError):
        read_range(file_path, 2, 2)


def test_read_uint16_le(tmp_path):
    file_path = tmp_path / "uint16.bin"
    file_path.write_bytes(bytes([0xAA, 0x34, 0x12, 0xBB]))

    result = read_uint16_le(file_path, 1)

    assert result == 4660


def test_read_uint32_le(tmp_path):
    file_path = tmp_path / "uint32.bin"
    file_path.write_bytes(bytes([0xAA, 0x78, 0x56, 0x34, 0x12, 0xBB]))

    result = read_uint32_le(file_path, 1)

    assert result == 305419896
