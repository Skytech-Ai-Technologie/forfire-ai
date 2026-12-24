"""Configuration loading for the ForFire pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    """Raised when a configuration file is missing or inconsistent."""


@dataclass(frozen=True)
class DatasetConfig:
    root: Path
    yaml_path: Path | None
    images_dir: str
    labels_dir: str
    split_source: str  # "directories" or "lists"
    splits: tuple[str, ...]
    class_mapping: dict[str, int]
    box_tolerance: float
    exclude_invalid_annotations: bool

    def split_dir(self, split: str, kind: str) -> Path:
        base = self.images_dir if kind == "images" else self.labels_dir
        return self.root / base / split

    def split_list_path(self, split: str) -> Path:
        return self.root / f"{split}.txt"


@dataclass(frozen=True)
class DuplicateConfig:
    near_distance: int
    max_report_pairs: int


@dataclass(frozen=True)
class DataConfig:
    dataset: DatasetConfig
    duplicates: DuplicateConfig
    raw: dict[str, Any] = field(default_factory=dict)


def _require(section: dict[str, Any], key: str, name: str) -> Any:
    if key not in section:
        raise ConfigError(f"Missing required key '{name}.{key}' in config")
    return section[key]


def load_data_config(path: str | Path, overrides: dict[str, Any] | None = None) -> DataConfig:
    """Load a data configuration file and apply optional overrides.

    ``overrides`` may contain ``split_source``, ``root`` or ``near_distance``.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    overrides = overrides or {}

    dataset_raw = dict(raw.get("dataset") or {})
    duplicates_raw = dict(raw.get("duplicates") or {})
    mapping_raw = dict(raw.get("class_mapping") or {})
    if "split_source" in overrides:
        dataset_raw["split_source"] = overrides["split_source"]
    if "root" in overrides:
        dataset_raw["root"] = overrides["root"]
    if "near_distance" in overrides:
        duplicates_raw["near_distance"] = overrides["near_distance"]

    root = Path(_require(dataset_raw, "root", "dataset"))
    if not root.is_absolute():
        root = (path.parent.parent / root).resolve()

    split_source = _require(dataset_raw, "split_source", "dataset")
    if split_source not in ("directories", "lists"):
        raise ConfigError(
            f"dataset.split_source must be 'directories' or 'lists', got {split_source!r}"
        )

    class_mapping: dict[str, int] = {}
    for name in ("fire", "smoke"):
        if name not in mapping_raw:
            raise ConfigError(
                f"class_mapping.{name} is required: map it to the numeric class id "
                "used in the dataset YAML. Class ids are never assumed."
            )
        class_mapping[name] = int(mapping_raw[name])

    tolerance = float(dataset_raw.get("box_tolerance", 1e-3))
    dataset = DatasetConfig(
        root=root,
        yaml_path=dataset_raw.get("yaml", "dataset.yaml"),
        images_dir=dataset_raw.get("images_dir", "images"),
        labels_dir=dataset_raw.get("labels_dir", "labels"),
        split_source=split_source,
        splits=tuple(dataset_raw.get("splits", ["train", "val", "test"])),
        class_mapping=class_mapping,
        box_tolerance=tolerance,
        exclude_invalid_annotations=bool(dataset_raw.get("exclude_invalid_annotations", True)),
    )
    duplicates = DuplicateConfig(
        near_distance=int(duplicates_raw.get("near_distance", 5)),
        max_report_pairs=int(duplicates_raw.get("max_report_pairs", 5000)),
    )
    return DataConfig(dataset=dataset, duplicates=duplicates, raw=raw)
