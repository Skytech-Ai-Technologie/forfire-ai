"""D-Fire dataset discovery, split resolution and manifest building."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from ..config import DatasetConfig
from .annotations import (
    IMAGE_EXTENSIONS,
    LabelParseResult,
    parse_label_file,
    parse_split_list,
    read_class_names,
    resolve_class_mapping,
    scene_label,
)

STATUSES = (
    "ok",
    "empty_label",
    "missing_label",
    "unreadable_image",
    "invalid_annotations",
    "duplicate_stem",
)

VALID_SPLIT_SOURCES = ("directories", "lists")


def discover_images(directory: Path) -> dict[str, Path]:
    """Return ``{stem: path}`` for supported images in a split directory."""
    images: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            stem = path.stem
            if stem in images:
                raise ValueError(
                    f"Two images share the stem '{stem}' in {directory}: "
                    f"{images[stem].name} and {path.name}"
                )
            images[stem] = path
    return images


def load_class_mapping(config: DatasetConfig) -> tuple[dict[str, int], dict[int, str]]:
    """Read the dataset YAML and resolve the fire/smoke class ids from it."""
    yaml_path = config.root / str(config.yaml_path)
    names = read_class_names(yaml_path)
    return resolve_class_mapping(names, config.class_mapping), names


def resolve_split_images(config: DatasetConfig, split: str) -> list[Path]:
    """Return the ordered image paths of a split according to ``split_source``.

    ``directories``: every image under ``<images_dir>/<split>`` belongs to the split.
    ``lists``: the split is defined by ``<root>/<split>.txt``; images are looked up
    by stem across all split directories because list files may point elsewhere.
    """
    if config.split_source == "directories":
        directory = config.split_dir(split, "images")
        if not directory.is_dir():
            raise FileNotFoundError(f"Image directory not found for split '{split}': {directory}")
        return list(discover_images(directory).values())

    if config.split_source == "lists":
        list_path = config.split_list_path(split)
        if not list_path.is_file():
            raise FileNotFoundError(f"Split list not found: {list_path}")
        lookup: dict[str, Path] = {}
        for other in config.splits:
            directory = config.split_dir(other, "images")
            if directory.is_dir():
                lookup.update(discover_images(directory))
        missing = [stem for stem in parse_split_list(list_path) if stem not in lookup]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} entries of {list_path.name} have no image on disk, "
                f"e.g. {missing[:3]}"
            )
        return [lookup[stem] for stem in parse_split_list(list_path)]

    raise ValueError(f"Unknown split_source {config.split_source!r}, expected {VALID_SPLIT_SOURCES}")


def find_label_file(config: DatasetConfig, image_path: Path, split: str) -> Path | None:
    """Return the label path for an image: same stem in ``<labels_dir>/<split>``."""
    for split_name in (split, *config.splits):
        candidate = config.split_dir(split_name, "labels") / f"{image_path.stem}.txt"
        if candidate.is_file():
            return candidate
    return None


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def read_image_size(path: Path) -> tuple[int, int]:
    """Read image dimensions from the header and confirm the file decodes."""
    with Image.open(path) as image:
        size = image.size
        image.verify()
    return size


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def build_manifest(
    config: DatasetConfig,
    read_images: bool = True,
    compute_hash: bool = True,
) -> dict:
    """Scan every split and build a portable manifest with per-image records.

    Records use dataset-root-relative paths only, so the manifest is portable
    between machines. An existing empty label file is a negative image
    (``empty_label``); a missing label file is unknown (``missing_label``).
    """
    mapping, names = load_class_mapping(config)
    valid_ids = set(names)
    split_images = {split: resolve_split_images(config, split) for split in config.splits}

    seen: dict[str, str] = {}
    entries = []
    for split, images in split_images.items():
        for image_path in images:
            entry = {
                "image": _relative(image_path, config.root),
                "split": split,
                "label": None,
                "width": None,
                "height": None,
                "object_count": 0,
                "class_counts": {"fire": 0, "smoke": 0, "other": 0},
                "scene_label": None,
                "sha256": None,
                "status": "ok",
                "errors": [],
                # Excluded images stay in the manifest (audit trail) but are never
                # turned into training, validation or test records.
                "excluded": False,
                "exclusion_reason": None,
            }
            key = f"{image_path.parent.name}/{image_path.name}"
            if key in seen:
                entry["status"] = "duplicate_stem"
                entry["errors"].append(f"also listed in {seen[key]}")
                entries.append(entry)
                continue
            seen[key] = split

            label_path = find_label_file(config, image_path, split)
            if label_path is not None:
                entry["label"] = _relative(label_path, config.root)
            parsed = (
                parse_label_file(label_path, valid_ids, config.box_tolerance)
                if label_path is not None
                else LabelParseResult(exists=False)
            )
            if not parsed.exists:
                entry["status"] = "missing_label"
                entry["errors"].append("label file missing (unknown, not a negative image)")
            elif parsed.errors:
                entry["status"] = "invalid_annotations"
                entry["errors"].extend(parsed.errors)

            if read_images:
                try:
                    entry["width"], entry["height"] = read_image_size(image_path)
                except Exception as error:  # unreadable or corrupt file
                    entry["status"] = "unreadable_image"
                    entry["errors"].append(f"unreadable image: {type(error).__name__}: {error}")

            counts = Counter(obj.class_id for obj in parsed.objects)
            entry["object_count"] = len(parsed.objects)
            for name, class_id in mapping.items():
                entry["class_counts"][name] = counts[class_id]
            entry["class_counts"]["other"] = sum(
                count for class_id, count in counts.items() if class_id not in mapping.values()
            )
            entry["scene_label"] = scene_label(parsed.objects, mapping)
            if entry["status"] == "ok" and not parsed.objects:
                entry["status"] = "empty_label"
            if config.exclude_invalid_annotations and entry["status"] in (
                "missing_label",
                "unreadable_image",
                "invalid_annotations",
                "duplicate_stem",
            ):
                entry["excluded"] = True
                entry["exclusion_reason"] = entry["status"]
            if compute_hash:
                entry["sha256"] = sha256_of(image_path)
            entries.append(entry)

    return {
        "dataset_root_name": config.root.name,
        "split_source": config.split_source,
        "exclude_invalid_annotations": config.exclude_invalid_annotations,
        "class_names": {str(cid): name for cid, name in sorted(names.items())},
        "class_mapping": mapping,
        "entries": entries,
    }


def count_clipped_boxes(entries: list[dict], root: Path, tolerance: float, valid_ids: set[int]) -> int:
    """Count usable boxes that overshoot the image by at most ``tolerance``.

    These are clipped to the image edge when the answer is built; the count is
    reported so the adjustment is never silent.
    """
    from .conversations import clip_box

    total = 0
    for entry in entries:
        parsed = parse_label_file(root / entry["label"], valid_ids, tolerance)
        for obj in parsed.objects:
            b = obj.box
            if clip_box([b.x_center, b.y_center, b.width, b.height], tolerance)[1]:
                total += 1
    return total


def summarize(manifest: dict) -> dict:
    """Compute the inspection summary from a manifest."""
    entries = manifest["entries"]
    by_split: dict[str, dict] = {}
    for split in sorted({entry["split"] for entry in entries}):
        subset = [entry for entry in entries if entry["split"] == split]
        kept = [entry for entry in subset if not entry["excluded"]]
        sizes = Counter((entry["width"], entry["height"]) for entry in subset if entry["width"])
        by_split[split] = {
            "images": len(subset),
            "label_files": sum(1 for entry in subset if entry["label"]),
            "status_counts": dict(sorted(Counter(entry["status"] for entry in subset).items())),
            "missing_label": sum(1 for entry in subset if entry["status"] == "missing_label"),
            "empty_label": sum(1 for entry in subset if entry["status"] == "empty_label"),
            "unreadable_image": sum(1 for entry in subset if entry["status"] == "unreadable_image"),
            "invalid_annotations": sum(
                1 for entry in subset if entry["status"] == "invalid_annotations"
            ),
            "objects_by_class": {
                name: sum(entry["class_counts"][name] for entry in subset)
                for name in ("fire", "smoke", "other")
            },
            "scene_labels": dict(
                sorted(Counter(entry["scene_label"] for entry in subset).items())
            ),
            "excluded": len(subset) - len(kept),
            "usable_images": len(kept),
            "usable_positive": sum(1 for entry in kept if entry["object_count"] > 0),
            "usable_negative": sum(1 for entry in kept if entry["object_count"] == 0),
            "distinct_sizes": len(sizes),
            "most_common_sizes": [
                {"width": w, "height": h, "count": c} for (w, h), c in sizes.most_common(5)
            ],
        }
    kept = [entry for entry in entries if not entry["excluded"]]
    return {
        "splits": by_split,
        "total_images": len(entries),
        "total_usable_images": len(kept),
        "total_excluded_images": len(entries) - len(kept),
    }


def save_manifest(manifest: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=1)


def load_manifest(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def entries_by_hash(entries: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        if entry["sha256"]:
            grouped[entry["sha256"]].append(entry)
    return grouped
