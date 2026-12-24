"""Fix E: tune the YOLO detector's scene confidence threshold on the validation split.

    python scripts/tune_yolo_threshold.py

The first detector evaluation used a fixed threshold of 0.25 that was never
tuned. Here the trained detector is run ONCE per split at a very low
confidence, every detection keeps its confidence, and scene labels are derived
offline for a grid of thresholds. The threshold is chosen on the validation
split (accuracy, then macro-F1 as tie-break) and applied unchanged to the
test split. Predictions and metrics are written in the same format as
scripts/evaluate_yolo.py so paired comparisons against the VLM work.

Outputs:
  outputs/reports/yolo_threshold_sweep.json
  outputs/metrics/<output-name>_test.json
  outputs/predictions/<output-name>_test.jsonl
No network: uses the local weights and the local dataset only.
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
FILES = {"train": "train.jsonl", "validation": "validation.jsonl", "test": "test.jsonl"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune YOLO scene confidence threshold on validation.")
    parser.add_argument("--run-id", default="yolo26n_dfire")
    parser.add_argument("--config", default="configs/yolo.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--evaluation-config", default="configs/evaluation.yaml")
    parser.add_argument("--output-name", default="yolo26n_dfire_tuned")
    parser.add_argument("--low-conf", type=float, default=0.01)
    parser.add_argument("--thresholds", default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.70,0.80,0.90")
    return parser.parse_args(argv)


def read_records(split: str, evaluation: dict) -> list[dict]:
    records = [json.loads(l) for l in (Path("data/processed") / FILES[split]).read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = json.loads(Path("data/processed/token_counts.json").read_text(encoding="utf-8"))
    return [r for r in records if counts.get(r["image"], {}).get("prompt_tokens", 0) <= int(evaluation["max_prompt_tokens"])]


def detect_all(model, root: Path, records: list[dict], low_conf: float, names: dict) -> tuple[list[list[dict]], list[float]]:
    predictions, seconds = [], []
    for number, record in enumerate(records, start=1):
        start = time.time()
        result = model.predict(str(root / record["image"]), conf=low_conf, verbose=False, device=0)[0]
        seconds.append(time.time() - start)
        h, w = result.orig_shape
        objects = []
        for box in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            objects.append({"class": str(names[int(box.cls[0])]).lower(),
                            "bbox_xywh_normalized": [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h],
                            "confidence": float(box.conf[0])})
        predictions.append(objects)
        if number % 500 == 0:
            print(f"    {number}/{len(records)}", flush=True)
    return predictions, seconds


def label_at(objects: list[dict], threshold: float) -> str:
    return SCENE_BY_CLASSES[frozenset(o["class"] for o in objects if o["confidence"] >= threshold)]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    candidates = [Path("runs/detect/outputs/yolo") / args.run_id, Path("outputs/yolo") / args.run_id]
    run_dir = next((c for c in candidates if (c / "weights" / "best.pt").is_file()), candidates[0])
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        print(f"ERROR: no trained detector at {best}", file=sys.stderr)
        return 2
    settings = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    evaluation = yaml.safe_load(Path(args.evaluation_config).read_text(encoding="utf-8"))["evaluation"]
    data_cfg = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    root = Path(data_cfg["dataset"]["root"])
    root = root if root.is_absolute() else (Path(args.data_config).resolve().parent.parent / root).resolve()
    old_threshold = float(settings["scene_conf_threshold"])
    thresholds = sorted({float(x) for x in args.thresholds.split(",")} | {old_threshold})

    val_records = read_records("validation", evaluation)
    test_records = read_records("test", evaluation)
    print(f"tuning threshold on {len(val_records)} validation records; evaluating on {len(test_records)} test records", flush=True)

    from ultralytics import YOLO

    model = YOLO(str(best))
    names = model.names
    print("  detecting on validation split ...", flush=True)
    val_objects, _ = detect_all(model, root, val_records, args.low_conf, names)
    val_truth = [extract_answer(r) for r in val_records]
    y_val = [a["scene_label"] for a in val_truth]

    sweep = []
    for threshold in thresholds:
        y_pred = [label_at(objects, threshold) for objects in val_objects]
        scene = classification_metrics(y_val, y_pred)
        sweep.append({"threshold": threshold, "accuracy": scene["accuracy"], "macro_f1": scene["macro_f1"]})
    best_row = max(sweep, key=lambda row: (row["accuracy"], row["macro_f1"]))
    chosen = best_row["threshold"]
    print(f"  chosen threshold {chosen:.2f}: val accuracy {best_row['accuracy']:.4f} macro-F1 {best_row['macro_f1']:.4f}", flush=True)

    print("  detecting on test split ...", flush=True)
    test_objects, test_seconds = detect_all(model, root, test_records, args.low_conf, names)
    test_truth = [extract_answer(r) for r in test_records]
    y_true = [a["scene_label"] for a in test_truth]
    leak_list = Path(evaluation["leak_free_list"])
    clean = set(json.loads(leak_list.read_text(encoding="utf-8"))["leak_free_test_images"][str(evaluation["leak_free_threshold"])]) if leak_list.is_file() else set()

    def evaluate_at(threshold: float) -> tuple[dict, list[str], list[list[dict]]]:
        objects_at = [[o for o in objs if o["confidence"] >= threshold] for objs in test_objects]
        y_pred = [SCENE_BY_CLASSES[frozenset(o["class"] for o in objs)] for objs in objects_at]
        out: dict = {"n": len(test_records), "note": f"scene labels derived from detections at confidence >= {threshold}"}

        def block(indices: list[int]) -> dict:
            yt = [y_true[i] for i in indices]
            yp = [y_pred[i] for i in indices]
            result = {"n": len(indices), "scene_classification": classification_metrics(yt, yp),
                      "scene_confidence_intervals_95": bootstrap_scene_ci(yt, yp, int(evaluation["bootstrap_resamples"]), int(evaluation["seed"]))}
            for flag in ("fire", "smoke"):
                tf = [test_truth[i][f"{flag}_detected"] for i in indices]
                pf = [any(o["class"] == flag for o in objects_at[i]) for i in indices]
                result[f"{flag}_flag"] = flag_counts(tf, pf)
                result[f"{flag}_flag_confidence_intervals_95"] = binary_ci(tf, pf, int(evaluation["bootstrap_resamples"]), int(evaluation["seed"]))
            per_image = [localization_metrics(test_truth[i]["objects"], objects_at[i]) for i in indices]
            result["localization"] = aggregate_localization(per_image)
            result["latency_seconds"] = {"median": round(statistics.median(test_seconds[i] for i in indices), 4),
                                          "mean": round(statistics.mean(test_seconds[i] for i in indices), 4)}
            return result

        all_indices = list(range(len(test_records)))
        out_all = block(all_indices)
        out_clean = block([i for i, r in enumerate(test_records) if r["image"] in clean]) if clean else None
        return out, y_pred, objects_at, out_all, out_clean

    sweep_test = []
    for threshold in thresholds:
        _, y_pred, _, out_all, _ = evaluate_at(threshold)
        sweep_test.append({"threshold": threshold, "accuracy": out_all["scene_classification"]["accuracy"],
                           "macro_f1": out_all["scene_classification"]["macro_f1"]})

    _, y_pred_chosen, objects_chosen, out_all, out_clean = evaluate_at(chosen)
    _, _, _, out_all_old, out_clean_old = evaluate_at(old_threshold)
    baseline = run_dir / "baseline_record.json"
    ultralytics_metrics = json.loads(baseline.read_text(encoding="utf-8"))["ultralytics_test_metrics"] if baseline.is_file() else None
    result = {"name": args.output_name, "split": "test", "weights": str(best), "confidence_threshold": chosen,
              "tuned_on": "validation", "low_conf_used_for_detection": args.low_conf,
              "ultralytics_map": ultralytics_metrics, "all": out_all, "leak_free": out_clean}
    metrics_path = Path("outputs/metrics") / f"{args.output_name}_test.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    pred_rows = []
    for record, label, objects in zip(test_records, y_pred_chosen, objects_chosen):
        classes = {o["class"] for o in objects}
        pred_rows.append({"image": record["image"], "split": "test", "mode": "predict", "schema_valid": True,
                          "answer": {"scene_label": label, "fire_detected": "fire" in classes,
                                     "smoke_detected": "smoke" in classes, "objects": objects}})
    pred_path = Path("outputs/predictions") / f"{args.output_name}_test.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.write_text("".join(json.dumps(r) + "\n" for r in pred_rows), encoding="utf-8")

    summary = {
        "run_id": args.run_id, "output_name": args.output_name, "weights": str(best),
        "validation_records": len(val_records), "test_records": len(test_records),
        "old_threshold": old_threshold, "chosen_threshold": chosen, "low_conf": args.low_conf,
        "validation_sweep": sweep, "test_sweep": sweep_test,
        "test_at_chosen": {"accuracy": out_all["scene_classification"]["accuracy"],
                           "macro_f1": out_all["scene_classification"]["macro_f1"],
                           "accuracy_ci": [out_all["scene_confidence_intervals_95"]["accuracy"]["low"],
                                           out_all["scene_confidence_intervals_95"]["accuracy"]["high"]],
                           "leak_free_accuracy": (out_clean or {}).get("scene_classification", {}).get("accuracy")},
        "test_at_old": {"threshold": old_threshold, "accuracy": out_all_old["scene_classification"]["accuracy"],
                        "macro_f1": out_all_old["scene_classification"]["macro_f1"],
                        "leak_free_accuracy": (out_clean_old or {}).get("scene_classification", {}).get("accuracy")},
        "ultralytics_map": ultralytics_metrics,
        "note": "threshold selected on validation split by accuracy (macro-F1 tie-break); test evaluated once at that threshold",
    }
    sweep_path = Path("outputs/reports/yolo_threshold_sweep.json")
    sweep_path.parent.mkdir(parents=True, exist_ok=True)
    sweep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nold threshold {old_threshold:.2f}: test acc {out_all_old['scene_classification']['accuracy']:.4f}")
    print(f"chosen threshold {chosen:.2f}: test acc {out_all['scene_classification']['accuracy']:.4f} "
          f"macro-F1 {out_all['scene_classification']['macro_f1']:.4f}")
    print(f"wrote {sweep_path}, {metrics_path}, {pred_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
