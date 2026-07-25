import json


def create_manifest(
    source_size: int,
    slot_orders: list[int],
) -> dict[str, int | list[int]]:
    """
    Create a manifest containing the source size and correct slot order.

    :param source_size: Original data size before block padding.
    :param slot_orders: Arena slots in original logical block order.
    :return: A manifest containing source_size and correct_order.
    :raises ValueError: If source_size is not positive, slot_order is
        empty, or a slot number is negative or repeated.
    """
    if source_size <= 0:
        raise ValueError("Source size must be a positive value")
    if not slot_orders:
        raise ValueError("Slot_order is empty.")
    for slot_order in slot_orders:
        if slot_order < 0:
            raise ValueError("Slot orders must be a nonnegative value")
    if len(set(slot_orders)) != len(slot_orders):
        raise ValueError("Slot order must not contain repeated slots.")
    manifest: dict[str, int | list[int]] = {
        "source_size": source_size,
        "correct_order": slot_orders.copy(),
    }
    return manifest


def save_manifest(
    path: str,
    manifest: dict[str, int | list[int]],
) -> None:
    """
    Save a BlockArena manifest as a UTF-8 JSON file.

    :param path: Destination path for the manifest file.
    :param manifest: Manifest created by create_manifest.
    :return: None.
    :raises OSError: If the manifest file cannot be written.
    """
    with open(path, "w", encoding="utf-8") as manifest_file:
        json.dump(
            manifest,
            manifest_file,
            indent=2,
            ensure_ascii=False,
        )


def load_manifest(
    path: str,
) -> dict[str, int | list[int]]:
    """
    Load and validate a BlockArena manifest from a UTF-8 JSON file.

    :param path: Path of the manifest JSON file.
    :return: A validated manifest containing source_size and correct_order.
    :raises OSError: If the manifest file cannot be read.
    :raises json.JSONDecodeError: If the file does not contain valid JSON.
    :raises ValueError: If the manifest structure or values are invalid.
    """
    with open(path, "r", encoding="utf-8") as manifest_file:
        manifest_data = json.load(manifest_file)

    if not isinstance(manifest_data, dict):
        raise ValueError("Manifest must be a JSON object.")

    expected_keys = {"source_size", "correct_order"}
    if set(manifest_data) != expected_keys:
        raise ValueError(
            "Manifest must contain source_size and correct_order."
        )

    source_size = manifest_data["source_size"]
    correct_order = manifest_data["correct_order"]

    if type(source_size) is not int:
        raise ValueError("Manifest source_size must be an integer.")

    if not isinstance(correct_order, list):
        raise ValueError("Manifest correct_order must be a list.")

    if any(type(slot) is not int for slot in correct_order):
        raise ValueError("Manifest slot numbers must be integers.")

    return create_manifest(source_size, correct_order)
