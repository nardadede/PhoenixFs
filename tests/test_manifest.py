import json

import pytest

from src.phoenixFs.blockarena.manifest import (
    create_manifest,
    load_manifest,
    save_manifest,
)


def test_create_manifest_contains_source_size_and_correct_order():
    manifest = create_manifest(
        source_size=10_000,
        slot_orders=[10, 11, 40],
    )

    assert manifest == {
        "source_size": 10_000,
        "correct_order": [10, 11, 40],
    }


def test_create_manifest_copies_slot_order():
    slot_orders = [10, 11, 40]

    manifest = create_manifest(
        source_size=10_000,
        slot_orders=slot_orders,
    )
    slot_orders.append(99)

    assert manifest["correct_order"] == [10, 11, 40]


def test_create_manifest_does_not_modify_slot_order():
    slot_orders = [3, 7, 8]
    original_slot_orders = slot_orders.copy()

    create_manifest(source_size=9_000, slot_orders=slot_orders)

    assert slot_orders == original_slot_orders


@pytest.mark.parametrize("source_size", [0, -1, -10_000])
def test_create_manifest_rejects_non_positive_source_size(source_size):
    with pytest.raises(ValueError):
        create_manifest(source_size=source_size, slot_orders=[1])


def test_create_manifest_rejects_empty_slot_order():
    with pytest.raises(ValueError):
        create_manifest(source_size=100, slot_orders=[])


@pytest.mark.parametrize("slot_orders", [[-1], [0, -1], [-10, 2]])
def test_create_manifest_rejects_negative_slots(slot_orders):
    with pytest.raises(ValueError):
        create_manifest(source_size=100, slot_orders=slot_orders)


def test_create_manifest_rejects_repeated_slots():
    with pytest.raises(ValueError):
        create_manifest(source_size=100, slot_orders=[2, 5, 2])


def test_save_manifest_writes_readable_json(tmp_path):
    manifest = create_manifest(
        source_size=10_000,
        slot_orders=[10, 11, 40],
    )
    manifest_path = tmp_path / "manifest.json"

    result = save_manifest(str(manifest_path), manifest)

    assert result is None
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest


def test_save_manifest_does_not_modify_manifest(tmp_path):
    manifest = create_manifest(source_size=100, slot_orders=[2, 5])
    original_manifest = {
        "source_size": manifest["source_size"],
        "correct_order": manifest["correct_order"].copy(),
    }

    save_manifest(str(tmp_path / "manifest.json"), manifest)

    assert manifest == original_manifest


def test_save_manifest_replaces_existing_file(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("old content", encoding="utf-8")
    manifest = create_manifest(source_size=100, slot_orders=[2, 5])

    save_manifest(str(manifest_path), manifest)

    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest


def test_load_manifest_reads_saved_manifest(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest = create_manifest(source_size=10_000, slot_orders=[10, 11, 40])
    save_manifest(str(manifest_path), manifest)

    result = load_manifest(str(manifest_path))

    assert result == manifest
    assert result is not manifest
    assert result["correct_order"] is not manifest["correct_order"]


def test_load_manifest_rejects_invalid_json(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("not valid JSON", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_manifest(str(manifest_path))


@pytest.mark.parametrize("manifest_data", [[], "manifest", 123, None])
def test_load_manifest_rejects_non_object_json(tmp_path, manifest_data):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_manifest(str(manifest_path))


@pytest.mark.parametrize(
    "manifest_data",
    [
        {"source_size": 100},
        {"correct_order": [1]},
        {"source_size": 100, "correct_order": [1], "extra": True},
    ],
)
def test_load_manifest_rejects_incorrect_keys(tmp_path, manifest_data):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_manifest(str(manifest_path))


@pytest.mark.parametrize("source_size", ["100", 10.5, True, None])
def test_load_manifest_rejects_non_integer_source_size(tmp_path, source_size):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"source_size": source_size, "correct_order": [1]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_manifest(str(manifest_path))


@pytest.mark.parametrize("correct_order", ["1,2", 1, {"slot": 1}, None])
def test_load_manifest_rejects_non_list_correct_order(tmp_path, correct_order):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"source_size": 100, "correct_order": correct_order}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_manifest(str(manifest_path))


@pytest.mark.parametrize("correct_order", [[1, "2"], [1, 2.5], [1, True]])
def test_load_manifest_rejects_non_integer_slots(tmp_path, correct_order):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"source_size": 100, "correct_order": correct_order}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_manifest(str(manifest_path))


@pytest.mark.parametrize(
    "manifest_data",
    [
        {"source_size": 0, "correct_order": [1]},
        {"source_size": 100, "correct_order": []},
        {"source_size": 100, "correct_order": [-1]},
        {"source_size": 100, "correct_order": [1, 1]},
    ],
)
def test_load_manifest_reuses_manifest_value_validation(tmp_path, manifest_data):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    with pytest.raises(ValueError):
        load_manifest(str(manifest_path))


def test_load_manifest_raises_when_file_does_not_exist(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_manifest(str(tmp_path / "missing.json"))
