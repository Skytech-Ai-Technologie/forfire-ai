"""Detect exact and near-duplicate images within and across splits.

Usage:
    python scripts/check_duplicates.py --config configs/data.yaml
    python scripts/check_duplicates.py --config configs/data.yaml --near-distance 6
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forfire.config import ConfigError, load_data_config  # noqa: E402
from forfire.data.dfire import build_manifest  # noqa: E402
from forfire.data.duplicates import (  # noqa: E402
    exact_duplicates,
    near_duplicate_pairs,
    perceptual_hashes,
    summarize_pairs,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report duplicate and split leakage.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split-source", choices=["directories", "lists"])
    parser.add_argument("--near-distance", type=int, help="Max dHash bit distance (default from config)")
    parser.add_argument("--output", help="Report JSON path (default outputs/reports/duplicates.json)")
    parser.add_argument("--skip-near", action="store_true", help="Only exact (sha256) duplicates")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    overrides = {}
    if args.split_source:
        overrides["split_source"] = args.split_source
    if args.near_distance is not None:
        overrides["near_distance"] = args.near_distance
    try:
        config = load_data_config(args.config, overrides or None)
    except (ConfigError, FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    root = config.dataset.root
    manifest = build_manifest(config.dataset, read_images=False, compute_hash=True)
    entries = manifest["entries"]
    split_of = {e["image"]: e["split"] for e in entries}

    exact = exact_duplicates(entries)
    exact_cross = [g for g in exact if g["cross_split"]]
    exact_images = {img for g in exact_cross for img in g["images"]}

    print(f"Split source: {config.dataset.split_source}")
    print(f"Images scanned: {len(entries)}")
    print(
        f"Exact duplicate groups: {len(exact)} "
        f"(cross-split: {len(exact_cross)}, images involved: {len(exact_images)})"
    )
    if exact_images:
        print("  cross-split images per split:", dict(Counter(split_of[i] for i in exact_images)))
    for group in exact_cross[:10]:
        print(f"  {group['splits']} e.g. {group['images'][:3]}")

    report = {
        "dataset_root": str(root),
        "split_source": config.dataset.split_source,
        "images_scanned": len(entries),
        "exact": {
            "groups": len(exact),
            "cross_split_groups": len(exact_cross),
            "cross_split_images_per_split": dict(
                sorted(Counter(split_of[i] for i in exact_images).items())
            ),
            "examples": exact_cross[:200],
        },
        "near": None,
    }

    if not args.skip_near:
        hashes, failed = perceptual_hashes(entries, root)
        distance = config.duplicates.near_distance
        pairs = near_duplicate_pairs(hashes, distance)
        near = summarize_pairs(pairs, split_of)
        within = defaultdict(int)
        for a, b, _ in pairs:
            if split_of[a] == split_of[b]:
                within[split_of[a]] += 1
        near["within_split_pairs"] = dict(sorted(within.items()))
        near["hamming_threshold"] = distance
        near["method"] = "64-bit dHash; pairs with Hamming distance <= threshold"
        cross_examples = [
            {"a": a, "b": b, "distance": d, "splits": [split_of[a], split_of[b]]}
            for a, b, d in pairs
            if split_of[a] != split_of[b]
        ][: config.duplicates.max_report_pairs]
        print()
        print(
            f"Near-duplicate pairs (dHash distance <= {distance}): {near['total_pairs']}, "
            f"cross-split: {near['cross_split_pairs']} "
            f"(images involved: {near['images_in_cross_split_pairs']})"
        )
        print(f"  within-split pairs: {near['within_split_pairs']}")
        # How many test images sit in a cross-split pair at each strictness level.
        sweep = {}
        for limit in range(distance + 1):
            close = [(a, b) for a, b, d in pairs if d <= limit and split_of[a] != split_of[b]]
            involved = {img for pair in close for img in pair}
            per_split = Counter(split_of[i] for i in involved)
            sweep[limit] = {
                "cross_split_pairs": len(close),
                "images_per_split": dict(sorted(per_split.items())),
            }
            print(f"  distance <= {limit}: cross-split pairs {len(close)}, images per split {dict(sorted(per_split.items()))}")
        near["threshold_sweep"] = sweep
        # Leak-free test lists for the evaluation: per strictness level, the test
        # images with no train/validation image within that hash distance.
        test_images = [e["image"] for e in entries if split_of[e["image"]] == "test"]
        leak_free = {}
        for limit in range(distance + 1):
            leaked = {img for a, b, d in pairs if d <= limit and split_of[a] != split_of[b]
                      for img in (a, b) if split_of[img] == "test"}
            leak_free[str(limit)] = sorted(img for img in test_images if img not in leaked)
            print(f"  leak-free test images at distance <= {limit}: {len(leak_free[str(limit)])} of {len(test_images)}")
        leak_path = Path(args.output or "outputs/reports/duplicates.json").with_name("leak_free_test_images.json")
        leak_path.write_text(json.dumps({
            "method": near["method"], "split_source": config.dataset.split_source,
            "test_images_total": len(test_images), "leak_free_test_images": leak_free}, indent=1), encoding="utf-8")
        print(f"Leak-free test lists saved to {leak_path}")
        print(f"  cross-split by split pair: {near['cross_split_by_split_pair']}")
        print(f"  cross-split images per split: {near['cross_split_images_per_split']}")
        if failed:
            print(f"  images that could not be hashed: {len(failed)}")
        report["near"] = near
        report["near"]["cross_split_examples"] = cross_examples
        report["near"]["unhashable_images"] = failed[:200]

    output = Path(args.output or "outputs/reports/duplicates.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
