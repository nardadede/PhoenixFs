import struct

def read_range(path, offset, length):
    """
    Read a range of bytes from a file.

    :param path: The path to the file.
    :param offset: The starting byte offset to read from.
    :param length: The number of bytes to read.
    :return: A bytes object containing the read data.
    """
    if offset < 0:
        raise ValueError("Offset must be non-negative")
    if length < 0:
        raise ValueError("Length must be non-negative")
    with open(path, 'rb') as f:
        f.seek(offset)
        data = f.read(length)
        if len(data) != length:
            raise EOFError("The requested byte range exceeds the file limit.")

        return data

def read_uint16_le(path, offset):
    """
    Read a 16-bit unsigned integer from a file in little-endian format.

    :param path: The path to the file.
    :param offset: The byte offset to read from.
    :return: The 16-bit unsigned integer read from the file.
    """
    data = read_range(path, offset, 2)
    return struct.unpack('<H', data)[0]

def read_uint32_le(path, offset):
    """
    Read a 32-bit unsigned integer from a file in little-endian format.

    :param path: The path to the file.
    :param offset: The byte offset to read from.
    :return: The 32-bit unsigned integer read from the file.
    """
    data = read_range(path, offset, 4)
    return struct.unpack('<I', data)[0]

    