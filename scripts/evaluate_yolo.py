"""Evaluate the YOLO baseline on exactly the VLM test records.

    python scripts/evaluate_yolo.py --run-id yolo26n_dfire

Two views of the same detector, on the same 3,130 test images the VLM uses:

* scene labels derived from its detections (comparable to VLM scene accuracy);
* box precision/recall at fixed IoU (comparable to the VLM box metrics).

Ultralytics mAP is reported separately and never compared to a scene accuracy.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402

from forfire.data.conversations import extract_answer  # noqa: E402
from forfire.evaluation.classification_metrics import (  # noqa: E402
    binary_ci,
    bootstrap_scene_ci,
    classification_metrics,
    flag_counts,
)
from forfire.evaluation.detection_metrics import aggregate_localization, localization_metrics  # noqa: E402

SCENE_BY_CLASSES = {frozenset(): "neither", frozenset(["fire"]): "fire_only",
                    frozenset(["smoke"]): "smoke_only", frozenset(["fire", "smoke"]): "fire_and_smoke"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the YOLO baseline.")
    parser.add_argument("--run-id", default="yolo26n_dfire")
    parser.add_argument("--config", default="configs/yolo.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--evaluation-config", default="configs/evaluation.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-name", default="yolo26n_dfire")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # train_yolo.py writes under runs/detect/outputs/yolo/<run_id>/ (Ultralytics
    # prefixes its default runs/detect dir); accept the legacy outputs/yolo path too.
    candidates = [Path("runs/detect/outputs/yolo") / args.run_id, Path("outputs/yolo") / args.run_id]
    run_dir = next((c for c in candidates if (c / "weights" / "best.pt").is_file()), candidates[0])
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        print(f"ERROR: no trained detector at {best}; run scripts/train_yolo.py first", file=sys.stderr)
        return 2
    settings = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    evaluation = yaml.safe_load(Path(args.evaluation_config).read_text(encoding="utf-8"))["evaluation"]
    data_cfg = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    root = Path(data_cfg["dataset"]["root"])
    root = root if root.is_absolute() else (Path(args.data_config).resolve().parent.parent / root).resolve()

    files = {"train": "train.jsonl", "validation": "validation.jsonl", "test": "test.jsonl"}
    records = [json.loads(l) for l in (Path("data/processed") / files[args.split]).read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = json.loads(Path("data/processed/token_counts.json").read_text(encoding="utf-8"))
    # identical test set to the VLM: same exclusion rule for over-length records
    records = [r for r in records if counts.get(r["image"], {}).get("prompt_tokens", 0) <= int(evaluation["max_prompt_tokens"])]

    from ultralytics import YOLO

    model = YOLO(str(best))
    names = model.names                                   # {id: name}
    threshold = float(settings["scene_conf_threshold"])
    predictions, seconds = [], []
    for number, record in enumerate(records, start=1):
        image_path = root / record["image"]
        start = time.time()
        result = model.predict(str(image_path), conf=threshold, verbose=False, device=0)[0]
        seconds.append(time.time() - start)
        objects = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            h, w = result.orig_shape
            objects.append({"class": str(names[int(box.cls[0])]).lower(),
                            "bbox_xywh_normalized": [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h],
                            "confidence": float(box.conf[0])})
        predictions.append(objects)
        if number % 200 == 0:
            print(f"  {number}/{len(records)}", flush=True)

    truth = [extract_answer(r) for r in records]
    y_true = [a["scene_label"] for a in truth]
    y_pred = [SCENE_BY_CLASSES[frozenset(o["class"] for o in objects)] for objects in predictions]
    # Per-image predictions in the same schema as the VLM files, so that
    # scripts/export_report.py can run a paired comparison against any VLM.
    pred_rows = []
    for record, label, objects in zip(records, y_pred, predictions):
        classes = {o["class"] for o in objects}
        pred_rows.append({
            "image": record["image"], "split": args.split, "mode": "predict",
            "schema_valid": True,
            "answer": {"scene_label": label, "fire_detected": "fire" in classes,
                       "smoke_detected": "smoke" in classes, "objects": objects},
        })
    pred_path = Path("outputs/predictions") / f"{args.output_name}_{args.split}.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.write_text("".join(json.dumps(r) + "\n" for r in pred_rows), encoding="utf-8")
    out: dict = {"n": len(records), "note": "scene labels derived from detections at the confidence threshold"}

    def block(indices: list[int]) -> dict:
        yt = [y_true[i] for i in indices]
        yp = [y_pred[i] for i in indices]
        scene = classification_metrics(yt, yp)
        result = {"n": len(indices), "scene_classification": scene,
                  "scene_confidence_intervals_95": bootstrap_scene_ci(yt, yp, int(evaluation["bootstrap_resamples"]), int(evaluation["seed"]))}
        for flag in ("fire", "smoke"):
            tf = [truth[i][f"{flag}_detected"] for i in indices]
            pf = [any(o["class"] == flag for o in predictions[i]) for i in indices]
            result[f"{flag}_flag"] = flag_counts(tf, pf)
        per_image = [localization_metrics(truth[i]["objects"], predictions[i]) for i in indices]
        result["localization"] = aggregate_localization(per_image)
        result["latency_seconds"] = {"median": round(statistics.median(s for s in (seconds[i] for i in indices)), 4),
                                      "mean": round(statistics.mean(seconds[i] for i in indices), 4)}
        return result

    all_indices = list(range(len(records)))
    out_all = block(all_indices)
    leak_list = Path(evaluation["leak_free_list"])
    if leak_list.is_file():
        clean = set(json.loads(leak_list.read_text(encoding="utf-8"))["leak_free_test_images"][str(evaluation["leak_free_threshold"])])
        out_clean = block([i for i, r in enumerate(records) if r["image"] in clean])
    else:
        out_clean = None
    baseline = run_dir / "baseline_record.json"
    ultralytics_metrics = json.loads(baseline.read_text(encoding="utf-8"))["ultralytics_test_metrics"] if baseline.is_file() else None
    result = {"name": args.output_name, "split": args.split, "weights": str(best), "confidence_threshold": threshold,
              "ultralytics_map": ultralytics_metrics, "all": out_all, "leak_free": out_clean}
    output = Path("outputs/metrics") / f"{args.output_name}_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    scene = out_all["scene_classification"]
    print(f"\nYOLO baseline on {len(records)} test images (confidence >= {threshold})")
    print(f"  scene accuracy {scene['accuracy']:.4f}   macro-F1 {scene['macro_f1']:.4f}")
    for flag in ("fire", "smoke"):
        m = out_all[f"{flag}_flag"]
        print(f"  {flag:<5} recall {m['recall']:.4f}  FPR {m['false_positive_rate']:.4f}")
    loc = out_all["localization"]["0.5"]
    print(f"  boxes @IoU0.5  fire P {loc['fire']['precision']:.4f} R {loc['fire']['recall']:.4f}   "
          f"smoke P {loc['smoke']['precision']:.4f} R {loc['smoke']['recall']:.4f}")
    if ultralytics_metrics:
        print(f"  Ultralytics mAP50 {ultralytics_metrics['map50']:.4f} (detection metric; not comparable to scene accuracy)")
    print(f"Metrics saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
