from src.phoenixFs.jpeg.markers import find_eoi, find_soi


def test_find_soi_at_start():
    data = bytes([0xFF, 0xD8, 0xAA, 0xBB])

    assert find_soi(data) == 0


def test_find_soi_after_prefix():
    data = bytes([0x00, 0x11, 0xFF, 0xD8, 0x22])

    assert find_soi(data) == 2


def test_find_soi_returns_minus_one_when_missing():
    data = bytes([0xAA, 0xBB, 0xCC, 0xDD])

    assert find_soi(data) == -1


def test_find_soi_returns_first_marker():
    data = bytes([0x00, 0xFF, 0xD8, 0x11, 0xFF, 0xD8])

    assert find_soi(data) == 1


def test_find_soi_does_not_match_separated_marker_bytes():
    data = bytes([0xFF, 0x00, 0xD8])

    assert find_soi(data) == -1


def test_find_eoi_at_start():
    data = bytes([0xFF, 0xD9, 0xAA, 0xBB])

    assert find_eoi(data) == 0


def test_find_eoi_after_prefix():
    data = bytes([0x00, 0x11, 0xFF, 0xD9, 0x22])

    assert find_eoi(data) == 2


def test_find_eoi_returns_minus_one_when_missing():
    data = bytes([0xAA, 0xBB, 0xCC, 0xDD])

    assert find_eoi(data) == -1


def test_find_eoi_returns_first_marker():
    data = bytes([0x00, 0xFF, 0xD9, 0x11, 0xFF, 0xD9])

    assert find_eoi(data) == 1


def test_find_eoi_does_not_match_separated_marker_bytes():
    data = bytes([0xFF, 0x00, 0xD9])

    assert find_eoi(data) == -1
