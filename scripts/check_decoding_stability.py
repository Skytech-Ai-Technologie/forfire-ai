"""How stable is the model's answer to the way it is generated?

    python scripts/check_decoding_stability.py --adapter outputs/adapters/<run> --name <exact-set> --sample 300

Two checks on a stratified sample of test images, for one adapter:

1. repeatability: generate again one image at a time and compare with the
   saved one-at-a-time predictions (they should be identical);
2. batch sensitivity: generate 8 images per call and compare the scene label,
   flags, object count and boxes with the one-at-a-time predictions.

This sets the noise floor for every comparison made with the batched protocol.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forfire.data.conversations import SCENE_LABELS, extract_answer  # noqa: E402
from forfire.evaluation.detection_metrics import iou_xywh  # noqa: E402


def bootstrap_rate(flags: list[bool], resamples: int = 1000, seed: int = 3407) -> dict:
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        drawn = [flags[rng.randrange(len(flags))] for _ in flags]
        values.append(sum(drawn) / len(drawn))
    values.sort()
    return {"rate": sum(flags) / len(flags) if flags else None,
            "ci95_low": values[int(0.025 * (resamples - 1))], "ci95_high": values[int(0.975 * (resamples - 1))]}


def same_label_flags(a: dict | None, b: dict | None) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    return (a.get("scene_label") == b.get("scene_label") and a.get("fire_detected") == b.get("fire_detected")
            and a.get("smoke_detected") == b.get("smoke_detected"))


def box_agreement(a: dict | None, b: dict | None) -> tuple[bool, list[float]]:
    """(same number of objects, IoU of each predicted box with the best same-class box in ``b``)."""
    ba = a.get("objects") if isinstance(a, dict) and isinstance(a.get("objects"), list) else []
    bb = b.get("objects") if isinstance(b, dict) and isinstance(b.get("objects"), list) else []
    ious = []
    for obj in ba:
        if not isinstance(obj, dict) or "bbox_xywh_normalized" not in obj:
            continue
        candidates = [o for o in bb if isinstance(o, dict) and o.get("class") == obj.get("class")
                      and isinstance(o.get("bbox_xywh_normalized"), list) and len(o["bbox_xywh_normalized"]) == 4]
        if candidates:
            ious.append(max(iou_xywh(obj["bbox_xywh_normalized"], c["bbox_xywh_normalized"]) for c in candidates))
    return len(ba) == len(bb), ious


def summarize(rows_new: list[dict], rows_saved: list[dict]) -> dict:
    text_same = [n["output_text"] == s["output_text"] for n, s in zip(rows_new, rows_saved)]
    label_same = [n["schema_valid"] and s["schema_valid"] and same_label_flags(n["answer"], s["answer"]) for n, s in zip(rows_new, rows_saved)]
    pairs = [box_agreement(n["answer"], s["answer"]) for n, s in zip(rows_new, rows_saved)]
    ious = [v for _, values in pairs for v in values]
    changes = Counter()
    for n, s in zip(rows_new, rows_saved):
        if n["schema_valid"] and s["schema_valid"] and not same_label_flags(n["answer"], s["answer"]):
            changes[f"{s['answer']['scene_label']} -> {n['answer']['scene_label']}"] += 1
    return {
        "images": len(rows_new),
        "identical_text_rate": bootstrap_rate(text_same),
        "same_scene_and_flags_rate": bootstrap_rate(label_same),
        "same_object_count_rate": sum(1 for same, _ in pairs if same) / len(pairs) if pairs else None,
        "box_iou_vs_saved": {"median": statistics.median(ious) if ious else None,
                             "p05": sorted(ious)[max(0, int(0.05 * (len(ious) - 1)))] if ious else None,
                             "boxes": len(ious)},
        "label_changes": dict(changes.most_common(12)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Decoding repeatability and batch-sensitivity check.")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--name", required=True, help="Saved one-at-a-time prediction set to compare with")
    parser.add_argument("--split", default="test")
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--model-config", default="configs/train_qwen3vl_2b.yaml")
    args = parser.parse_args(argv)

    import warnings as _warnings
    import yaml

    from forfire.inference.predictor import load_predictor, predict, predict_batch
    _warnings.filterwarnings("ignore", "Kwargs passed to")

    root = Path("dfire").resolve()
    records = [json.loads(l) for l in Path(f"data/processed/{'validation' if args.split == 'validation' else args.split}.jsonl")
               .read_text(encoding="utf-8").splitlines() if l.strip()]
    saved = {r["image"]: r for r in (json.loads(l) for l in Path(f"outputs/predictions/{args.name}_{args.split}.jsonl")
                                     .read_text(encoding="utf-8").splitlines() if l.strip())}
    counts = json.loads(Path("data/processed/token_counts.json").read_text(encoding="utf-8"))
    limit = int(yaml.safe_load(Path("configs/evaluation.yaml").read_text(encoding="utf-8"))["evaluation"]["max_prompt_tokens"])
    rng = random.Random(args.seed)
    by_scene: dict[str, list[dict]] = {label: [] for label in SCENE_LABELS}
    for record in sorted(records, key=lambda r: r["image"]):
        if record["image"] in saved and counts.get(record["image"], {}).get("prompt_tokens", 0) <= limit:
            by_scene[extract_answer(record)["scene_label"]].append(record)
    per_scene = max(1, args.sample // len(SCENE_LABELS))
    sample: list[dict] = []
    for group in by_scene.values():
        rng.shuffle(group)
        sample += group[:per_scene]
    print(f"Sample: {len(sample)} test images ({dict(Counter(extract_answer(r)['scene_label'] for r in sample))})", flush=True)

    model, processor = load_predictor(yaml.safe_load(Path(args.model_config).read_text(encoding="utf-8"))["model"], args.adapter)
    predict(model, processor, sample[0], root, max_new_tokens=16)

    print("Repeating one image at a time ...", flush=True)
    again: list[dict] = []
    for i, record in enumerate(sample, start=1):
        again.append(predict(model, processor, record, root, max_new_tokens=512))
        if i % 25 == 0 or i == len(sample):
            print(f"  {i}/{len(sample)}", flush=True)
    reference = [saved[r["image"]] for r in sample]
    repeat = summarize(again, reference)
    print(f"  identical text {repeat['identical_text_rate']['rate']:.3f}, "
          f"same scene and flags {repeat['same_scene_and_flags_rate']['rate']:.3f}", flush=True)

    print(f"Generating {args.batch_size} images per call ...", flush=True)
    batched: list[dict] = []
    count = 0
    for start in range(0, len(sample), args.batch_size):
        end = min(start + args.batch_size, len(sample))
        batched += predict_batch(model, processor, sample[start:end], root, max_new_tokens=512)
        count += end - start
        print(f"  {count}/{len(sample)}", flush=True)
    batch = summarize(batched, reference)
    print(f"  identical text {batch['identical_text_rate']['rate']:.3f}, "
          f"same scene and flags {batch['same_scene_and_flags_rate']['rate']:.3f}", flush=True)

    report = {"adapter": args.adapter, "reference_set": args.name, "split": args.split, "batch_size": args.batch_size,
              "sample": dict(Counter(extract_answer(r)["scene_label"] for r in sample)),
              "repeat_one_at_a_time_vs_saved": repeat, "batched_vs_saved": batch,
              "note": "batch agreement sets the noise floor for comparisons made with the batched protocol"}
    output = Path("outputs/reports/decoding_stability.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
