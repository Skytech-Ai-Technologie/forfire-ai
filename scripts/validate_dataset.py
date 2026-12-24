"""Validate every label and image; exit non-zero if the dataset is not usable.

Usage:
    python scripts/validate_dataset.py --config configs/data.yaml
    python scripts/validate_dataset.py --config configs/data.yaml --split-source lists
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forfire.config import ConfigError, load_data_config  # noqa: E402
from forfire.data.dfire import build_manifest, save_manifest, summarize  # noqa: E402

BLOCKING = ("missing_label", "unreadable_image", "invalid_annotations", "duplicate_stem")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a D-Fire style dataset.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split-source", choices=["directories", "lists"])
    parser.add_argument("--output", help="Report JSON path (default outputs/reports/validation.json)")
    parser.add_argument(
        "--manifest", help="Write the full per-image manifest JSON here"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_data_config(
            args.config, {"split_source": args.split_source} if args.split_source else None
        )
    except (ConfigError, FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    manifest = build_manifest(config.dataset, read_images=True, compute_hash=True)
    summary = summarize(manifest)
    mapping = manifest["class_mapping"]
    names = manifest["class_names"]
    print(f"Class mapping: " + ", ".join(f"{n}={mapping[n]}" for n in ("fire", "smoke")))
    print(f"YAML classes: {names}")
    counts: Counter[str] = Counter()
    error_kinds: Counter[str] = Counter()
    failures = []
    for entry in manifest["entries"]:
        counts[entry["status"]] += 1
        if entry["status"] in BLOCKING:
            failures.append(entry)
        for error in entry["errors"]:
            kind = error.split(":")[-1].strip() if ":" in error else error
            error_kinds[kind] += 1
    for split, info in summary["splits"].items():
        print(
            f"[{split}] images={info['images']} ok={info['status_counts'].get('ok', 0)} "
            f"negative={info['empty_label']} problems={len([f for f in failures if f['split'] == split])}"
        )
    print(f"Status counts: {dict(counts)}")
    if error_kinds:
        print("Error kinds:")
        for kind, count in error_kinds.most_common(12):
            print(f"  {count:>6}  {kind}")
    for entry in failures[:25]:
        print(f"  FAIL {entry['image']}: {'; '.join(entry['errors'])}")

    report = {
        "dataset_root": str(config.dataset.root),
        "split_source": config.dataset.split_source,
        "class_mapping": mapping,
        "class_names": names,
        "summary": summary,
        "status_counts": dict(counts),
        "error_kinds": dict(error_kinds.most_common()),
        "valid": not failures,
        "failures": [
            {"image": e["image"], "split": e["split"], "status": e["status"], "errors": e["errors"]}
            for e in failures
        ],
    }
    output = Path(args.output or "outputs/reports/validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport saved to {output}")
    if args.manifest:
        save_manifest(manifest, Path(args.manifest))
        print(f"Manifest saved to {args.manifest}")
    if failures:
        print(f"\nVALIDATION FAILED: {len(failures)} images need attention.")
        return 1
    print("\nVALIDATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
