"""YOLO annotation parsing, validation and bounding-box helpers."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ClassMappingError(Exception):
    """Raised when class ids cannot be mapped to fire/smoke unambiguously."""


@dataclass(frozen=True)
class Box:
    """Normalized YOLO centre-format box: [x_center, y_center, width, height]."""

    x_center: float
    y_center: float
    width: float
    height: float

    def to_xyxy_pixels(self, image_width: int, image_height: int) -> list[float]:
        """Convert to pixel-space corner-format [x1, y1, x2, y2] of the original image."""
        return [
            (self.x_center - self.width / 2) * image_width,
            (self.y_center - self.height / 2) * image_height,
            (self.x_center + self.width / 2) * image_width,
            (self.y_center + self.height / 2) * image_height,
        ]


@dataclass(frozen=True)
class Annotation:
    class_id: int
    box: Box


@dataclass
class LabelParseResult:
    objects: list[Annotation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    exists: bool = True

    @property
    def ok(self) -> bool:
        return self.exists and not self.errors


def _finite(value: float) -> bool:
    return math.isfinite(value)


def parse_label_text(text: str, valid_class_ids: set[int], tolerance: float) -> LabelParseResult:
    """Parse YOLO label text into validated annotations.

    Every line is ``class_id x_center y_center width height`` with values
    normalized to [0, 1]. Any malformed line is recorded as an error.
    """
    result = LabelParseResult()
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            result.errors.append(f"line {number}: expected 5 fields, got {len(parts)}")
            continue
        try:
            class_id = int(parts[0])
            values = [float(item) for item in parts[1:]]
        except ValueError:
            result.errors.append(f"line {number}: non-numeric field")
            continue
        if class_id not in valid_class_ids:
            result.errors.append(f"line {number}: unknown class id {class_id}")
            continue
        if not all(_finite(v) for v in values):
            result.errors.append(f"line {number}: non-finite coordinate")
            continue
        x, y, w, h = values
        if w <= 0 or h <= 0:
            result.errors.append(f"line {number}: non-positive width/height")
            continue
        if not (-tolerance <= x <= 1 + tolerance and -tolerance <= y <= 1 + tolerance):
            result.errors.append(f"line {number}: centre outside [0, 1]")
            continue
        if w > 1 + tolerance or h > 1 + tolerance:
            result.errors.append(f"line {number}: width/height exceeds 1")
            continue
        if (
            x - w / 2 < -tolerance
            or y - h / 2 < -tolerance
            or x + w / 2 > 1 + tolerance
            or y + h / 2 > 1 + tolerance
        ):
            result.errors.append(f"line {number}: box extends outside the image")
            continue
        result.objects.append(Annotation(class_id, Box(x, y, w, h)))
    return result


def parse_label_file(path: Path, valid_class_ids: set[int], tolerance: float) -> LabelParseResult:
    """Parse a label file. A missing file is reported through ``exists=False``."""
    if not path.is_file():
        return LabelParseResult(exists=False, errors=[f"label file not found: {path.name}"])
    return parse_label_text(path.read_text(encoding="utf-8"), valid_class_ids, tolerance)


def read_class_names(yaml_path: Path) -> dict[int, str]:
    """Read ``{class_id: name}`` from a dataset YAML ``names`` entry."""
    with yaml_path.open("r", encoding="utf-8") as handle:
        content = yaml.safe_load(handle) or {}
    names = content.get("names")
    if names is None:
        raise ClassMappingError(f"No 'names' entry in {yaml_path}")
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, list):
        return {index: str(value) for index, value in enumerate(names)}
    raise ClassMappingError(f"Unsupported 'names' format in {yaml_path}: {type(names).__name__}")


def _normalize(name: str) -> str:
    return name.strip().lower()


def resolve_class_mapping(
    names: dict[int, str], configured: dict[str, int]
) -> dict[str, int]:
    """Resolve ``{"fire": id, "smoke": id}`` from the dataset YAML and config.

    The configured mapping is authoritative but must agree with the YAML class
    names; a mismatch or an ambiguous name stops with a clear error.
    """
    resolved: dict[str, int] = {}
    for target in ("fire", "smoke"):
        matches = [cid for cid, name in names.items() if _normalize(name) == target]
        configured_id = configured[target]
        if len(matches) == 1:
            if matches[0] != configured_id:
                raise ClassMappingError(
                    f"Class mapping conflict for '{target}': dataset YAML says id "
                    f"{matches[0]}, config says {configured_id}. Fix class_mapping in the config."
                )
            resolved[target] = matches[0]
        elif len(matches) == 0:
            # Not exactly recognizable: only an explicit, existing configured id is accepted.
            if configured_id not in names:
                raise ClassMappingError(
                    f"No class named '{target}' in the dataset YAML and configured id "
                    f"{configured_id} does not exist. Classes found: {names}. "
                    "Set class_mapping in the config to the right id."
                )
            resolved[target] = configured_id
        else:
            raise ClassMappingError(
                f"Dataset YAML has several classes named '{target}': {matches}. Ambiguous."
            )
    if resolved["fire"] == resolved["smoke"]:
        raise ClassMappingError("fire and smoke map to the same class id")
    return resolved


def class_names_for_objects(
    objects: list[Annotation], mapping: dict[str, int]
) -> list[str]:
    """Return the fire/smoke name for each annotation, or 'other' if unmapped."""
    inverse = {cid: name for name, cid in mapping.items()}
    return [inverse.get(obj.class_id, "other") for obj in objects]


def scene_label(objects: list[Annotation], mapping: dict[str, int]) -> str:
    """Derive the scene label strictly from the annotated objects."""
    has_fire = any(obj.class_id == mapping["fire"] for obj in objects)
    has_smoke = any(obj.class_id == mapping["smoke"] for obj in objects)
    if has_fire and has_smoke:
        return "fire_and_smoke"
    if has_fire:
        return "fire_only"
    if has_smoke:
        return "smoke_only"
    return "neither"


def parse_split_list(path: Path) -> list[str]:
    """Read a YOLO split list file and return image stems, preserving order.

    Entries are often absolute paths written on another machine; only the file
    name is used, so the list stays portable.
    """
    stems: list[str] = []
    seen: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip().replace("\\", "/")
        if not line:
            continue
        stem = Path(line).stem
        if stem in seen:
            raise ValueError(f"Duplicate entry in {path.name}: {stem}")
        seen.add(stem)
        stems.append(stem)
    return stems
