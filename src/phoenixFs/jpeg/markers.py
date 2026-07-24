SOI = b'\xFF\xD8'
EOI = b'\xFF\xD9'


def find_soi(data: bytes) -> int:
    """
    Find the Start of Image (SOI) marker in JPEG data.

    :param data: A bytes object containing JPEG data.
    :return: The index of the SOI marker, or -1 if not found.
    """
    index = data.find(SOI)
    return index


def find_eoi(data: bytes) -> int:
    """
    Find the End of Image (EOI) marker in JPEG data.

    :param data: A bytes object containing JPEG data.
    :return: The index of the EOI marker, or -1 if not found.
    """
    index = data.find(EOI)
    return index