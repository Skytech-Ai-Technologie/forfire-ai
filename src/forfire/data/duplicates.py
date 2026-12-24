"""Exact and perceptual duplicate detection across dataset splits."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .dfire import entries_by_hash


def dhash(path: Path, hash_size: int = 8) -> int:
    """Compute a difference hash (``hash_size`` bits squared) of a grayscale thumbnail."""
    with Image.open(path) as image:
        resized = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        pixels = resized.tobytes()
    bits = 0
    for row in range(hash_size):
        for column in range(hash_size):
            left = pixels[row * (hash_size + 1) + column]
            right = pixels[row * (hash_size + 1) + column + 1]
            bits = (bits << 1) | int(left > right)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def exact_duplicates(entries: list[dict]) -> list[dict[str, object]]:
    """Group entries with identical file content (sha256)."""
    groups = []
    for digest, members in entries_by_hash(entries).items():
        if len(members) > 1:
            groups.append(
                {
                    "sha256": digest,
                    "splits": dict(Counter(m["split"] for m in members)),
                    "cross_split": len({m["split"] for m in members}) > 1,
                    "images": [m["image"] for m in members],
                }
            )
    return groups


def perceptual_hashes(entries: list[dict], root: Path) -> tuple[dict[str, int], list[str]]:
    """Return ``{image: dhash}`` for every readable image, plus the unreadable ones."""
    hashes: dict[str, int] = {}
    failed: list[str] = []
    for entry in entries:
        path = root / entry["image"]
        try:
            hashes[entry["image"]] = dhash(path)
        except Exception:
            failed.append(entry["image"])
    return hashes, failed


def near_duplicate_pairs(
    hashes: dict[str, int], max_distance: int, bands: int = 4
) -> list[tuple[str, str, int]]:
    """Find pairs whose hashes differ by at most ``max_distance`` bits.

    Candidates come from banding: two hashes within ``max_distance`` bits share at
    least one of ``bands`` equal bit-slices, so only those are compared.
    """
    width = 64 // bands
    masks = [((1 << width) - 1) << (shift * width) for shift in range(bands)]
    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for image, value in hashes.items():
        for band, mask in enumerate(masks):
            buckets[(band, value & mask)].append(image)
    candidates: set[tuple[str, str]] = set()
    for members in buckets.values():
        if 1 < len(members) <= 5000:
            for i, first in enumerate(members):
                for second in members[i + 1 :]:
                    candidates.add((first, second) if first < second else (second, first))
    pairs = []
    for first, second in candidates:
        distance = hamming(hashes[first], hashes[second])
        if distance <= max_distance:
            pairs.append((first, second, distance))
    pairs.sort()
    return pairs


def summarize_pairs(pairs: list[tuple[str, str, int]], split_of: dict[str, str]) -> dict:
    cross = [(a, b, d) for a, b, d in pairs if split_of[a] != split_of[b]]
    involved = {image for a, b, _ in cross for image in (a, b)}
    by_pair = Counter(tuple(sorted((split_of[a], split_of[b]))) for a, b, _ in cross)
    return {
        "total_pairs": len(pairs),
        "cross_split_pairs": len(cross),
        "images_in_cross_split_pairs": len(involved),
        "cross_split_by_split_pair": {f"{a}|{b}": n for (a, b), n in sorted(by_pair.items())},
        "cross_split_images_per_split": dict(
            sorted(Counter(split_of[i] for i in involved).items())
        ),
    }
