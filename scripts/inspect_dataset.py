"""Inspect the D-Fire dataset: discover its structure and print a full report.

Usage:
    python scripts/inspect_dataset.py --data-root dfire
    python scripts/inspect_dataset.py --config configs/data.yaml --split-source lists
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forfire.config import ConfigError, load_data_config  # noqa: E402
from forfire.data.dfire import build_manifest, save_manifest, summarize  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a D-Fire style YOLO dataset.")
    parser.add_argument("--config", help="Path to configs/data.yaml")
    parser.add_argument("--data-root", help="Dataset root (used when --config is omitted)")
    parser.add_argument(
        "--split-source",
        choices=["directories", "lists"],
        help="Override where splits are read from",
    )
    parser.add_argument("--output", help="Write the report JSON here")
    parser.add_argument(
        "--manifest", help="Write the full per-image manifest JSON here"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Skip image decoding and content hashes"
    )
    return parser.parse_args(argv)


def print_report(report: dict) -> None:
    print(f"Dataset root      : {report['dataset_root']}")
    print(f"Split source      : {report['split_source']}")
    print(f"Class names (YAML): {report['class_names']}")
    print(f"Resolved mapping  : {report['class_mapping']}")
    print()
    for split, info in report["summary"]["splits"].items():
        print(f"[{split}]")
        print(f"  images              : {info['images']}")
        print(f"  label files         : {info['label_files']}")
        print(f"  missing labels      : {info['missing_label']}")
        print(f"  empty labels        : {info['empty_label']} (negative images)")
        print(f"  unreadable images   : {info['unreadable_image']}")
        print(f"  invalid annotations : {info['invalid_annotations']}")
        print(f"  excluded            : {info['excluded']}")
        print(f"  usable images       : {info['usable_images']} "
              f"(positive {info['usable_positive']}, negative {info['usable_negative']})")
        print(f"  objects by class    : {info['objects_by_class']}")
        print(f"  scene labels        : {info['scene_labels']}")
        print(f"  distinct sizes      : {info['distinct_sizes']}")
        print(f"  most common sizes   : {info['most_common_sizes']}")
    print()
    print(f"Total images: {report['summary']['total_images']} "
          f"(usable {report['summary']['total_usable_images']}, "
          f"excluded {report['summary']['total_excluded_images']})")
    if report["problem_examples"]:
        print("\nProblem examples:")
        for item in report["problem_examples"]:
            print(f"  {item['status']:<22} {item['image']}: {'; '.join(item['errors'])}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    overrides = {k: v for k, v in (("split_source", args.split_source),) if v}
    try:
        if args.config:
            config = load_data_config(args.config, overrides)
        elif args.data_root:
            base = Path(args.data_root)
            if not (base / "dataset.yaml").is_file():
                raise ConfigError(f"No dataset.yaml found in {base}")
            # Class ids are read from the dataset YAML; defaults 0=fire/1=smoke are
            # only accepted when the YAML names agree (resolve_class_mapping enforces it).
            overrides["root"] = str(base.resolve())
            config = load_data_config(
                Path(__file__).resolve().parents[1] / "configs" / "data.yaml", overrides
            )
        else:
            raise ConfigError("Pass --data-root or --config")
    except (ConfigError, FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    manifest = build_manifest(
        config.dataset, read_images=not args.quick, compute_hash=not args.quick
    )
    summary = summarize(manifest)
    problems = [
        {"image": e["image"], "status": e["status"], "errors": e["errors"]}
        for e in manifest["entries"]
        if e["status"] not in ("ok", "empty_label")
    ]
    report = {
        "dataset_root": str(config.dataset.root),
        "split_source": config.dataset.split_source,
        "class_names": manifest["class_names"],
        "class_mapping": manifest["class_mapping"],
        "summary": summary,
        "problem_count": len(problems),
        "problem_examples": problems[:25],
    }
    print_report(report)

    output = Path(args.output or "outputs/reports/dataset_inspection.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport saved to {output}")
    if args.manifest:
        save_manifest(manifest, Path(args.manifest))
        print(f"Manifest saved to {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
