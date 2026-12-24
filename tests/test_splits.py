"""Tests for split resolution and manifest building on a synthetic dataset."""
import pytest

from forfire.config import load_data_config
from forfire.data.annotations import parse_split_list
from forfire.data.dfire import build_manifest, resolve_split_images, summarize
from forfire.data.duplicates import dhash, exact_duplicates, hamming, near_duplicate_pairs


def _image(path, color=(200, 40, 40), size=(32, 24)):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def make_dataset(tmp_path, names="  0: smoke\n  1: fire\n"):
    (tmp_path / "dataset.yaml").write_text(f"names:\n{names}", encoding="utf-8")
    cases = {
        "train": {"a1": "1 0.5 0.5 0.2 0.2\n", "a2": "", "a3": None, "a4": "1 9 9 1 1\n"},
        "val": {"b1": "0 0.5 0.5 0.2 0.2\n0 0.8 0.8 0.1 0.1\n", "b2": ""},
        "test": {"c1": "1 0.5 0.5 0.2 0.2\n0 0.2 0.2 0.1 0.1\n", "c2": ""},
    }
    for split, items in cases.items():
        for stem, label in items.items():
            _image(tmp_path / "images" / split / f"{stem}.jpg")
            if label is not None:
                (tmp_path / "labels" / split).mkdir(parents=True, exist_ok=True)
                (tmp_path / "labels" / split / f"{stem}.txt").write_text(label, encoding="utf-8")
    return tmp_path


def make_config(tmp_path, split_source="directories"):
    config = tmp_path / "configs" / "data.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        "dataset:\n"
        "  root: dfire\n"
        f"  split_source: {split_source}\n"
        "class_mapping:\n  fire: 1\n  smoke: 0\n",
        encoding="utf-8",
    )
    return load_data_config(config)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dfire"
    root.mkdir()
    make_dataset(root)
    return root, make_config(root.parent)


def test_directory_splits(dataset):
    root, config = dataset
    splits = {s: [p.stem for p in resolve_split_images(config.dataset, s)] for s in config.dataset.splits}
    assert splits == {"train": ["a1", "a2", "a3", "a4"], "val": ["b1", "b2"], "test": ["c1", "c2"]}


def test_manifest_statuses_distinguish_missing_and_empty(dataset):
    _, config = dataset
    manifest = build_manifest(config.dataset)
    status = {e["image"].split("/")[-1][:-4]: e["status"] for e in manifest["entries"]}
    assert status["a1"] == "ok"
    assert status["a2"] == "empty_label"      # negative image
    assert status["a3"] == "missing_label"    # unknown
    assert status["a4"] == "invalid_annotations"
    scene = {e["image"].split("/")[-1][:-4]: e["scene_label"] for e in manifest["entries"]}
    assert scene["a1"] == "fire_only"
    assert scene["b1"] == "smoke_only"
    assert scene["c1"] == "fire_and_smoke"
    assert scene["a2"] == "neither"


def test_manifest_uses_relative_paths_and_reads_sizes(dataset):
    root, config = dataset
    manifest = build_manifest(config.dataset)
    for entry in manifest["entries"]:
        assert not entry["image"].startswith(("C:", "/", str(root)))
        assert (entry["width"], entry["height"]) == (32, 24)
        assert len(entry["sha256"]) == 64
    summary = summarize(manifest)
    assert summary["total_images"] == 8
    assert summary["splits"]["train"]["empty_label"] == 1
    assert summary["splits"]["train"]["missing_label"] == 1
    assert summary["splits"]["val"]["objects_by_class"] == {"fire": 0, "smoke": 2, "other": 0}
    # invalid/missing/unreadable images are excluded, negative images are not
    assert summary["total_usable_images"] == 6 and summary["total_excluded_images"] == 2
    assert summary["splits"]["train"]["excluded"] == 2
    excluded = {e["image"].split("/")[-1][:-4] for e in manifest["entries"] if e["excluded"]}
    assert excluded == {"a3", "a4"}


def test_unreadable_image_is_reported(dataset):
    root, config = dataset
    (root / "images" / "val" / "b2.jpg").write_bytes(b"not a jpeg")
    manifest = build_manifest(config.dataset)
    entry = next(e for e in manifest["entries"] if e["image"].endswith("b2.jpg"))
    assert entry["status"] == "unreadable_image"


def test_wrong_class_mapping_stops(dataset):
    root, _ = dataset
    config = root.parent / "configs" / "data.yaml"
    config.write_text(
        "dataset:\n  root: dfire\n  split_source: directories\n"
        "class_mapping:\n  fire: 0\n  smoke: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="conflict"):
        build_manifest(load_data_config(config).dataset)


def test_list_splits_reassign_images(dataset):
    # A list file overrides the folder layout; absolute foreign paths are tolerated.
    root, _ = dataset
    (root / "train.txt").write_text(
        "C:\\other\\machine\\dfire\\images\\val\\b1.jpg\nC:/x/images/test/c1.jpg\n", encoding="utf-8"
    )
    config = make_config(root.parent, split_source="lists")
    (root / "val.txt").write_text("images/train/a1.jpg\n", encoding="utf-8")
    (root / "test.txt").write_text("images/train/a2.jpg\n", encoding="utf-8")
    assert [p.name for p in resolve_split_images(config.dataset, "train")] == ["b1.jpg", "c1.jpg"]
    manifest = build_manifest(config.dataset, read_images=False, compute_hash=False)
    split = {e["image"].split("/")[-1]: e["split"] for e in manifest["entries"]}
    assert split == {"b1.jpg": "train", "c1.jpg": "train", "a1.jpg": "val", "a2.jpg": "test"}
    # the label is still found next to the image's own folder
    b1 = next(e for e in manifest["entries"] if e["image"].endswith("b1.jpg"))
    assert b1["label"] == "labels/val/b1.txt" and b1["object_count"] == 2


def test_list_entry_without_image_is_an_error(dataset):
    root, _ = dataset
    config = make_config(root.parent, split_source="lists")
    for split in ("train", "val", "test"):
        (root / f"{split}.txt").write_text("images/train/a1.jpg\n", encoding="utf-8")
    (root / "test.txt").write_text("images/train/nope.jpg\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no image on disk"):
        resolve_split_images(config.dataset, "test")


def test_parse_split_list_rejects_duplicates(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text("a.jpg\nb.jpg\na.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        parse_split_list(path)


def test_exact_and_near_duplicates(tmp_path):
    from PIL import Image

    root = tmp_path

    def textured(path, size, scale=1):
        # A smooth ramp survives resizing, so a resized copy hashes almost identically.
        # It rises then falls so its hash differs from that of a flat image.
        w, h = size
        image = Image.new("RGB", size)
        image.putdata(
            [(abs(2 * x - w) * 255 // w * scale % 256, y * 255 // h, (x + y) * 255 // (w + h))
             for y in range(h) for x in range(w)]
        )
        image.save(path)

    # Flat-colour images all hash to 0, so duplicates are built from textured content.
    for name in ("d1.jpg", "d2.jpg"):
        textured(root / name, (64, 48))
    textured(root / "d1_resized.jpg", (128, 96))
    textured(root / "other.jpg", (64, 48), scale=3)
    Image.new("RGB", (64, 48), (10, 200, 30)).save(root / "flat.jpg")
    entries = [
        {"image": n, "split": s}
        for n, s in (("d1.jpg", "train"), ("d2.jpg", "test"), ("d1_resized.jpg", "test"),
                     ("other.jpg", "train"), ("flat.jpg", "test"))
    ]
    from forfire.data.dfire import sha256_of

    for entry in entries:
        entry["sha256"] = sha256_of(root / entry["image"])
    groups = exact_duplicates(entries)
    assert len(groups) == 1 and groups[0]["cross_split"]
    assert groups[0]["images"] == ["d1.jpg", "d2.jpg"] and groups[0]["splits"] == {"train": 1, "test": 1}

    hashes = {e["image"]: dhash(root / e["image"]) for e in entries}
    assert hamming(hashes["d1.jpg"], hashes["d1_resized.jpg"]) <= 2
    pairs = {(a, b) for a, b, _ in near_duplicate_pairs(hashes, 2)}
    assert ("d1.jpg", "d1_resized.jpg") in pairs
    assert ("d1.jpg", "other.jpg") not in pairs
    assert ("d1.jpg", "flat.jpg") not in pairs


def test_dhash_is_order_independent_of_near_pairs(tmp_path):
    hashes = {"a": 0b00000000, "b": 0b00000001, "c": 0b11111111}
    assert near_duplicate_pairs(hashes, 0) == []
    assert near_duplicate_pairs(hashes, 1) == [("a", "b", 1)]
