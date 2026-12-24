"""Generate VLM instruction records (train/validation/test JSONL) from the dataset.

Usage:
    # small stratified review sample with rendered boxes (default: 16 records)
    python scripts/prepare_vlm_data.py --config configs/data.yaml --sample 16

    # full dataset
    python scripts/prepare_vlm_data.py --config configs/data.yaml
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image, ImageDraw  # noqa: E402

from forfire.config import ConfigError, load_data_config  # noqa: E402
from forfire.data.annotations import parse_label_file  # noqa: E402
from forfire.data.conversations import PROMPT, build_record, extract_answer, validate_record
from forfire.data.dfire import count_clipped_boxes  # noqa: E402
from forfire.data.dfire import build_manifest, summarize  # noqa: E402

SPLIT_FILES = {"train": "train.jsonl", "val": "validation.jsonl", "test": "test.jsonl"}
COLORS = {"fire": (255, 90, 0), "smoke": (120, 150, 200)}
SCENES = ("fire_only", "smoke_only", "fire_and_smoke", "neither")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate VLM instruction records.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split-source", choices=["directories", "lists"])
    parser.add_argument("--sample", type=int, metavar="N", help="Stratified review sample of N records (train split only)")
    parser.add_argument("--sample-split", default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--review-dir", default=None, help="Render sampled images with boxes here (sample mode)")
    parser.add_argument("--no-review", action="store_true", help="Do not render review images")
    return parser.parse_args(argv)


def render_review(image_path: Path, record: dict, out_path: Path) -> None:
    answer = extract_answer(record)
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        draw = ImageDraw.Draw(image)
        for obj in answer["objects"]:
            x, y, w, h = obj["bbox_xywh_normalized"]
            box = [(x - w / 2) * image.width, (y - h / 2) * image.height,
                   (x + w / 2) * image.width, (y + h / 2) * image.height]
            color = COLORS[obj["class"]]
            draw.rectangle(box, outline=color, width=max(2, image.width // 320))
            draw.text((box[0] + 3, box[1] + 3), obj["class"], fill=color)
        draw.rectangle([0, 0, image.width, 18], fill=(0, 0, 0))
        draw.text((4, 3), f"{record['split']}  scene_label={answer['scene_label']}  objects={len(answer['objects'])}",
                  fill=(255, 255, 255))
        image.save(out_path, quality=85)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    overrides = {"split_source": args.split_source} if args.split_source else None
    try:
        config = load_data_config(args.config, overrides)
    except (ConfigError, FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    root = config.dataset.root

    manifest = build_manifest(config.dataset, read_images=True, compute_hash=False)
    mapping = manifest["class_mapping"]
    inverse = {cid: name for name, cid in mapping.items()}
    usable = [e for e in manifest["entries"] if not e["excluded"]]
    excluded_reasons = Counter(e["exclusion_reason"] for e in manifest["entries"] if e["excluded"])
    print(f"Split source: {config.dataset.split_source}")
    print(f"Images: {len(manifest['entries'])}, usable: {len(usable)}, excluded: {dict(excluded_reasons)}")

    def make_record(entry: dict) -> dict:
        # JSON turns the class ids into strings; the parser needs integers.
        valid_ids = {int(cid) for cid in manifest["class_names"]}
        parsed = parse_label_file(root / entry["label"], valid_ids, config.dataset.box_tolerance)
        if not parsed.ok or len(parsed.objects) != entry["object_count"]:
            raise RuntimeError(
                f"Label re-parse disagrees with the manifest for {entry['image']}: "
                f"{len(parsed.objects)} objects, errors {parsed.errors}"
            )
        objects = []
        for obj in parsed.objects:
            b = obj.box
            objects.append((inverse[obj.class_id], [b.x_center, b.y_center, b.width, b.height]))
        return build_record(entry, objects, mapping)

    clipped = count_clipped_boxes(
        usable, root, config.dataset.box_tolerance, {int(cid) for cid in manifest["class_names"]}
    )
    print(f"Boxes clipped to the image edge (overshoot <= {config.dataset.box_tolerance}): {clipped}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"prompt": PROMPT, "split_source": config.dataset.split_source,
                     "class_mapping": mapping, "excluded": dict(excluded_reasons),
                     "boxes_clipped_to_edge": clipped, "splits": {}}
    all_ok = True

    if args.sample:
        if args.sample < 1:
            print("ERROR: --sample must be a positive integer", file=sys.stderr)
            return 2
        pool = [e for e in usable if e["split"] == args.sample_split]
        rng = random.Random(args.seed)
        per_scene = max(1, args.sample // len(SCENES))
        chosen: list[dict] = []
        for scene in SCENES:
            candidates = sorted((e for e in pool if e["scene_label"] == scene), key=lambda e: e["image"])
            rng.shuffle(candidates)
            chosen.extend(candidates[:per_scene])
        records = [make_record(e) for e in chosen]
        review_dir = Path(args.review_dir or "outputs/review")
        if not args.no_review:
            review_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"sample_{args.sample_split}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            for entry, record in zip(chosen, records):
                errors = validate_record(record)
                if errors or not (root / record["image"]).is_file():
                    all_ok = False
                    print(f"  INVALID {record['image']}: {errors}")
                handle.write(json.dumps(record) + "\n")
                answer = extract_answer(record)
                print(f"[{answer['scene_label']:<15}] {record['image']}  objects={len(answer['objects'])}")
                if not args.no_review:
                    name = f"{answer['scene_label']}__{Path(record['image']).stem}.jpg"
                    render_review(root / record["image"], record, review_dir / name)
        print(f"\nSample: {len(records)} records -> {out_path}")
        if not args.no_review:
            print(f"Review images -> {review_dir}")
        summary["sample"] = {"count": len(records), "seed": args.seed, "split": args.sample_split,
                             "scene_labels": dict(Counter(e["scene_label"] for e in chosen))}
    else:
        for split, file_name in SPLIT_FILES.items():
            entries = [e for e in usable if e["split"] == split]
            records = [make_record(e) for e in entries]
            out_path = output_dir / file_name
            invalid = 0
            with out_path.open("w", encoding="utf-8") as handle:
                for record in records:
                    errors = validate_record(record)
                    if errors or not (root / record["image"]).is_file():
                        invalid += 1
                        all_ok = False
                        print(f"  INVALID {record['image']}: {errors}")
                    handle.write(json.dumps(record) + "\n")
            scene = Counter(e["scene_label"] for e in entries)
            objects_per_image = [e["object_count"] for e in entries]
            answer_chars = [len(r["messages"][1]["content"][0]["text"]) for r in records]
            summary["splits"][split] = {
                "records": len(records),
                "invalid_records": invalid,
                "scene_labels": dict(sorted(scene.items())),
                "objects_by_class": {n: sum(e["class_counts"][n] for e in entries) for n in ("fire", "smoke")},
                "max_objects_per_image": max(objects_per_image, default=0),
                "mean_objects_per_image": round(sum(objects_per_image) / len(objects_per_image), 2) if objects_per_image else 0,
                "answer_chars_max": max(answer_chars, default=0),
                "answer_chars_mean": round(sum(answer_chars) / len(answer_chars), 1) if answer_chars else 0,
            }
            print(f"[{split}] {summary['splits'][split]}")
            print(f"  -> {out_path}")
        summary["dataset_summary"] = summarize(manifest)

    summary["records_valid"] = all_ok
    (output_dir / ("sample_summary.json" if args.sample else "vlm_data_summary.json")).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if not all_ok:
        print("FAILED: some generated records are invalid.", file=sys.stderr)
        return 1
    if not args.sample:
        print(f"\nAll {sum(s['records'] for s in summary['splits'].values())} records validated: "
              "answer JSON parses, schema valid, boxes in range, image files exist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
