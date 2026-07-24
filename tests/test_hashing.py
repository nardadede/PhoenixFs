import hashlib

from src.phoenixFs.core.hashing import sha256_file


def test_sha256_file_matches_known_abc_hash(tmp_path):
    file_path = tmp_path / "abc.bin"
    file_path.write_bytes(b"abc")

    result = sha256_file(file_path)

    assert result == (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )


def test_sha256_file_handles_empty_file(tmp_path):
    file_path = tmp_path / "empty.bin"
    file_path.write_bytes(b"")

    result = sha256_file(file_path)

    assert result == (
        "e3b0c44298fc1c149afbf4c8996fb924"
        "27ae41e4649b934ca495991b7852b855"
    )


def test_sha256_file_handles_multiple_blocks(tmp_path):
    file_path = tmp_path / "large.bin"
    content = bytes(range(256)) * 40
    file_path.write_bytes(content)

    result = sha256_file(file_path)

    assert result == hashlib.sha256(content).hexdigest()
