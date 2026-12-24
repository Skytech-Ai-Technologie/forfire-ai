"""Fix F (part 2): evaluate any external or hard-negative image set, offline.

    python scripts/evaluate_custom_set.py --adapter outputs/adapters/full_e1_visionlora \
        --images data/external/images --labels data/external/labels.csv --name external

Put your images in the --images folder and a CSV at --labels with at least
two columns:

    image,scene_label
    fog_001.jpg,neither
    smoke_014.jpg,smoke_only

scene_label is one of fire_only, smoke_only, fire_and_smoke, neither.
Optional columns fire_detected and smoke_detected (true/false) are derived
from scene_label when absent. For hard negatives (fog, steam, dust, sunset)
label them all "neither": the false-positive rate on this set is the number
that matters.

Resumable: images already present in the predictions file are skipped. If the
labels file does not exist the script prints instructions and exits 0, so the
double-click file never crashes on an empty folder. Run with the Python that
has Unsloth installed (no network needed: local model cache + local adapter).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402

from forfire.data.conversations import PROMPT, extract_answer  # noqa: E402
from forfire.evaluation.classification_metrics import (  # noqa: E402
    binary_ci,
    bootstrap_scene_ci,
    classification_metrics,
    flag_counts,
)

FLAGS = {
    "fire_only": (True, False),
    "smoke_only": (False, True),
    "fire_and_smoke": (True, True),
    "neither": (False, False),
}


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def truth_from_row(row: dict) -> dict:
    label = (row.get("scene_label") or "").strip()
    if label not in FLAGS:
        raise ValueError(f"row {row.get('image')!r} has invalid scene_label {label!r}")
    fire, smoke = FLAGS[label]
    return {"scene_label": label, "fire_detected": fire, "smoke_detected": smoke}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an adapter on an external image set.")
    parser.add_argument("--adapter", default="outputs/adapters/full_e1_visionlora")
    parser.add_argument("--images", default="data/external/images")
    parser.add_argument("--labels", default="data/external/labels.csv")
    parser.add_argument("--name", default="external")
    parser.add_argument("--model-config", default="configs/train_qwen3vl_2b.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args(argv)

    images_dir, labels_path = Path(args.images), Path(args.labels)
    if not labels_path.is_file():
        print("External / hard-negative evaluation is not configured yet.\n")
        print(f"1. Create the folder {images_dir}")
        print(f"2. Put your images in it (fog, steam, dust, sunset, other cameras ...)")
        print(f"3. Create {labels_path} with columns: image,scene_label")
        print("   scene_label is one of fire_only, smoke_only, fire_and_smoke, neither.")
        print("   Hard negatives are labelled 'neither'.")
        print("4. Double-click this file again. Results go to outputs/reports/external_<name>.json\n")
        return 0

    rows = read_rows(labels_path)
    rows = [r for r in rows if (r.get("image") or "").strip()]
    if not rows:
        print(f"ERROR: {labels_path} has no rows", file=sys.stderr)
        return 2
    missing = [r["image"] for r in rows if not (images_dir / r["image"]).is_file()]
    if missing:
        print(f"ERROR: {len(missing)} labelled images are missing under {images_dir}, e.g. {missing[:3]}", file=sys.stderr)
        return 2

    pred_path = Path("outputs/predictions") / f"{args.name}_external.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if pred_path.is_file():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    row = json.loads(line)
                    done[row["image"]] = row
                except json.JSONDecodeError:
                    pass
    todo = [r for r in rows if r["image"] not in done]
    if todo:
        import torch
        import warnings as _warnings

        from forfire.inference.predictor import load_predictor, predict
        _warnings.filterwarnings("ignore", "Kwargs passed to")

        model_config = yaml.safe_load(Path(args.model_config).read_text(encoding="utf-8"))
        adapter = None if args.adapter in (None, "none") else args.adapter
        print(f"loading adapter {adapter}; {len(todo)} of {len(rows)} images to run", flush=True)
        model, processor = load_predictor(model_config["model"], adapter)
        started = time.time()
        with pred_path.open("a", encoding="utf-8") as handle:
            for index, row in enumerate(todo, start=1):
                record = {
                    "image": row["image"], "split": "external",
                    "messages": [
                        {"role": "user", "content": [{"type": "image", "image": row["image"]},
                                                     {"type": "text", "text": PROMPT}]},
                        {"role": "assistant", "content": [{"type": "text", "text": "{}"}]},
                    ],
                }
                out = predict(model, processor, record, images_dir, max_new_tokens=int(args.max_new_tokens))
                handle.write(json.dumps(out) + "\n")
                handle.flush()
                done[out["image"]] = out
                if index % 10 == 0 or index == len(todo):
                    print(f"  {index}/{len(todo)}  {time.time() - started:.0f}s", flush=True)

    truth = [truth_from_row(r) for r in rows]
    preds = [done[r["image"]] for r in rows]
    y_true = [t["scene_label"] for t in truth]
    y_pred = ["invalid" if not p.get("schema_valid") else p["answer"]["scene_label"] for p in preds]
    scene = classification_metrics(y_true, y_pred)
    present = [label for label in scene["labels"] if label in set(y_true)]
    scene["labels_present"] = present
    scene["macro_f1_present_labels"] = (
        sum(scene["per_class"][label]["f1"] for label in present) / len(present) if present else 0.0
    )
    distances = [int(r["dfire_min_dhash"]) for r in rows if (r.get("dfire_min_dhash") or "").strip().lstrip("-").isdigit()]
    result: dict = {
        "name": args.name, "n": len(rows), "adapter": args.adapter, "images": str(images_dir),
        "scene_classification": scene,
        "label_counts": {label: y_true.count(label) for label in scene["labels"]},
        "closest_dhash_to_dfire": min(distances) if distances else None,
        "scene_confidence_intervals_95": bootstrap_scene_ci(y_true, y_pred, int(args.resamples), int(args.seed)),
        "schema_valid_rate": sum(1 for p in preds if p.get("schema_valid")) / len(rows),
    }
    for flag in ("fire", "smoke"):
        tf = [t[f"{flag}_detected"] for t in truth]
        pf = [p["answer"][f"{flag}_detected"] if p.get("schema_valid") else None for p in preds]
        result[f"{flag}_flag"] = flag_counts(tf, pf)
        result[f"{flag}_flag_confidence_intervals_95"] = binary_ci(tf, pf, int(args.resamples), int(args.seed))
    out_path = Path("outputs/reports") / f"external_{args.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nexternal set '{args.name}' (n={len(rows)})")
    print(f"  scene accuracy {scene['accuracy']:.4f}   macro-F1 {scene['macro_f1']:.4f}   schema valid {100 * result['schema_valid_rate']:.1f}%")
    for flag in ("fire", "smoke"):
        m = result[f"{flag}_flag"]
        print(f"  {flag:<5} recall {m['recall']:.4f}  false-positive rate {m['false_positive_rate']:.4f}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
