import hashlib


def sha256_file(path):
    """
    Compute the SHA-256 hash of a file.

    :param path: The path to the file.
    :return: The SHA-256 hash as a hexadecimal string.
    """

    sha256_hash = hashlib.sha256()
    with open(path, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()