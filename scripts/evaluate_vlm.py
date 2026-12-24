"""Evaluate a base or adapted model on a dataset split with real metrics.

    # fine-tuned model on the test split (resumable)
    python scripts/evaluate_vlm.py --config configs/evaluation.yaml --adapter outputs/adapters/<run>

    # zero-shot base model
    python scripts/evaluate_vlm.py --config configs/evaluation.yaml --adapter none --name base

    # recompute metrics from saved predictions, no GPU needed
    python scripts/evaluate_vlm.py --config configs/evaluation.yaml --name base --metrics-only

Run inference with the Python environment that has Unsloth installed.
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
from forfire.evaluation.json_metrics import json_metrics  # noqa: E402

SPLIT_FILES = {"train": "train.jsonl", "validation": "validation.jsonl", "test": "test.jsonl"}
LATENCY_LIMIT = 600.0   # seconds; single-image times above this spanned an interruption


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a ForFire VLM on a split.")
    parser.add_argument("--config", default="configs/evaluation.yaml")
    parser.add_argument("--model-config", default="configs/train_qwen3vl_2b.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--adapter", help="Adapter directory, or 'none' for the base model")
    parser.add_argument("--name", help="Name of this prediction set (default: adapter folder name)")
    parser.add_argument("--split", choices=list(SPLIT_FILES), help="Override the evaluated split")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N eligible records (smoke test)")
    parser.add_argument("--metrics-only", action="store_true", help="Recompute metrics from saved predictions")
    return parser.parse_args(argv)


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, skipping an incomplete last line left by an interrupted run."""
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    for number, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rows.append(json.loads(stripped))
        except json.JSONDecodeError:
            if number != len(lines) - 1:
                raise
            # A run killed mid-write leaves one truncated final line; drop only that.
            print(f"WARNING: dropped an incomplete last line in {path.name} (interrupted write)", flush=True)
    return rows


def dataset_root(args: argparse.Namespace) -> Path:
    root = Path(load_yaml(args.data_config)["dataset"]["root"])
    return root if root.is_absolute() else (Path(args.data_config).resolve().parent.parent / root).resolve()


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def eligible_records(records: list[dict], counts: dict, max_prompt_tokens: int) -> tuple[list[dict], int]:
    """Records the model can process; the rule is identical for every model."""
    kept = [r for r in records if counts.get(r["image"], {}).get("prompt_tokens", 0) <= max_prompt_tokens]
    return kept, len(records) - len(kept)


def run_predictions(args, settings: dict, records: list[dict], root: Path, prediction_path: Path) -> list[dict]:
    import torch
    import warnings as _warnings

    from forfire.inference.predictor import load_predictor, predict, predict_batch
    _warnings.filterwarnings("ignore", "Kwargs passed to")
    from forfire.models.unsloth_loader import environment_report

    model_config = load_yaml(args.model_config)
    adapter = None if args.adapter in (None, "none") else args.adapter
    started = time.time()
    model, processor = load_predictor(model_config["model"], adapter)
    torch.cuda.reset_peak_memory_stats()
    for record in records[: int(settings["warmup_images"])]:
        predict(model, processor, record, root, max_new_tokens=16)

    done = read_jsonl(prediction_path) if prediction_path.is_file() else []
    done_images = {row["image"] for row in done}
    print(f"{len(done)} predictions already saved; {len(records) - len(done_images)} to go", flush=True)
    load_seconds = time.time() - started
    run_start = time.time()
    total = len(records)
    batch_size = max(1, int(settings.get("batch_size", 1)))
    pending: list[dict] = []

    def flush() -> None:
        if not pending:
            return
        new_rows = (predict_batch(model, processor, pending, root, max_new_tokens=int(settings["max_new_tokens"]))
                    if len(pending) > 1 else
                    [predict(model, processor, pending[0], root, max_new_tokens=int(settings["max_new_tokens"]))])
        with prediction_path.open("a", encoding="utf-8") as handle:
            for new_row in new_rows:
                new_row["hit_token_cap"] = new_row["new_tokens"] >= int(settings["max_new_tokens"])
                handle.write(json.dumps(new_row) + "\n")
        pending.clear()

    for number, record in enumerate(records, start=1):
        if record["image"] in done_images:
            continue
        pending.append(record)
        if len(pending) >= batch_size:
            flush()
        if number % 25 == 0 or number == total:
            elapsed = time.time() - run_start
            rate = number / elapsed if elapsed else 0.0
            print(f"  {number}/{total}  {rate:.3f} img/s  elapsed {elapsed / 60:.1f} min  "
                  f"remaining ~{(total - number) / rate / 60:.0f} min", flush=True)
    flush()
    peak = {
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
    }
    meta = {
        "adapter": adapter, "model": model_config["model"]["name"], "load_and_warmup_seconds": round(load_seconds, 1),
        "gpu_memory": peak, "environment": environment_report(), "batch_size": batch_size,
        "protocol": "one image at a time" if batch_size == 1 else f"{batch_size} images per generate call",
    }
    (prediction_path.with_suffix(".meta.json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return read_jsonl(prediction_path)


def efficiency_metrics(rows: list[dict], meta: dict) -> dict:
    # Latency is only meaningful for images generated on their own; a batched
    # row carries the time of its whole batch.
    single = [r for r in rows if r.get("mode", "single") == "single"]
    # A prediction whose timer spanned a sleep or interruption of the PC is not
    # a latency measurement; anything beyond LATENCY_LIMIT seconds is one.
    interrupted = [r for r in single if r["seconds"] > LATENCY_LIMIT]
    single = [r for r in single if r["seconds"] <= LATENCY_LIMIT]
    seconds = [r["seconds"] for r in single]
    tokens = [r["new_tokens"] for r in rows]
    tps = [r["new_tokens"] / r["seconds"] for r in single if r["seconds"] > 0]
    adapter = meta.get("adapter")
    size = None
    if adapter and Path(adapter).is_dir():
        size = round(sum(p.stat().st_size for p in Path(adapter).rglob("*") if p.is_file()) / 1e6, 2)
    return {
        "images": len(rows),
        "protocol": meta.get("protocol", "one image at a time"),
        "latency_images_measured": len(single),
        "latency_images_excluded_as_interrupted": len(interrupted),
        "latency_seconds": {k: (round(v, 3) if v is not None else None) for k, v in
                            (("mean", statistics.mean(seconds) if seconds else None),
                             ("median", statistics.median(seconds) if seconds else None),
                             ("p95", percentile(seconds, 0.95)), ("max", max(seconds) if seconds else None))},
        "latency_includes": "image file read, image preprocessing and full generation for one image",
        "new_tokens": {"mean": round(statistics.mean(tokens), 1) if tokens else None,
                       "max": max(tokens) if tokens else None},
        "generation_tokens_per_second": {k: (round(v, 2) if v is not None else None) for k, v in
                                         (("median", statistics.median(tps) if tps else None),
                                          ("p5", percentile(tps, 0.05)))},
        "images_hitting_token_cap": sum(1 for r in rows if r.get("hit_token_cap")),
        "adapter_size_mb": size,
        "gpu_memory": meta.get("gpu_memory"),
        "environment": meta.get("environment"),
    }


def compute_metrics(records: list[dict], rows: list[dict], meta: dict, settings: dict, root: Path) -> dict:
    by_image = {r["image"]: r for r in rows}
    records = [r for r in records if r["image"] in by_image]
    rows = [by_image[r["image"]] for r in records]
    truth_answers = [extract_answer(r) for r in records]
    y_true = [a["scene_label"] for a in truth_answers]
    y_pred = ["invalid" if not r["schema_valid"] else r["answer"]["scene_label"] for r in rows]
    out = {"n": len(records), "image_root": str(root)}

    out["scene_classification"] = classification_metrics(y_true, y_pred)
    out["scene_confidence_intervals_95"] = bootstrap_scene_ci(
        y_true, y_pred, int(settings["bootstrap_resamples"]), int(settings["seed"]))
    for flag in ("fire", "smoke"):
        truth_flag = [a[f"{flag}_detected"] for a in truth_answers]
        pred_flag = [r["answer"][f"{flag}_detected"] if r["schema_valid"] else None for r in rows]
        out[f"{flag}_flag"] = flag_counts(truth_flag, pred_flag)
        out[f"{flag}_flag_confidence_intervals_95"] = binary_ci(
            truth_flag, pred_flag, int(settings["bootstrap_resamples"]), int(settings["seed"]))

    per_image = []
    for answer, row in zip(truth_answers, rows):
        predicted = row["answer"]["objects"] if (row["schema_valid"] and isinstance(row["answer"].get("objects"), list)) else []
        predicted = [o for o in predicted if isinstance(o, dict)]
        per_image.append(localization_metrics(answer["objects"], predicted))
    out["localization"] = aggregate_localization(per_image)
    out["localization_note"] = ("one-to-one greedy matching by class and IoU; predicted boxes carry no "
                                "confidence score, so no AP/mAP is reported")
    out["structured_output"] = json_metrics(truth_answers, [r["output_text"] for r in rows])
    out["efficiency"] = efficiency_metrics(rows, meta)
    return out


def metrics_on_subsets(records, rows, meta, settings, root, leak_list: Path | None) -> dict:
    result = {"all": compute_metrics(records, rows, meta, settings, root)}
    if leak_list and leak_list.is_file():
        thresholds = json.loads(leak_list.read_text(encoding="utf-8"))
        key = str(settings.get("leak_free_threshold", 1))
        clean = set(thresholds["leak_free_test_images"][key])
        before = result["all"]["n"]
        clean_records = [r for r in records if r["image"] in clean]
        clean_rows = [r for r in rows if r["image"] in clean]
        result["leak_free"] = compute_metrics(clean_records, clean_rows, meta, settings, root)
        result["leak_free"]["definition"] = (
            f"test images with no train/validation image within dHash distance <= {key}")
        result["leak_free"]["excluded_from_all"] = before - len(clean_records)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_yaml(args.config)["evaluation"]
    paths = load_yaml(args.config)["paths"]
    if args.adapter is None and not args.metrics_only:
        print("ERROR: pass --adapter <dir> or --adapter none", file=sys.stderr)
        return 2
    name = args.name or (Path(args.adapter).name if args.adapter not in (None, "none") else "base")
    split = args.split or settings["split"]
    root = dataset_root(args)
    records_all = read_jsonl(Path("data/processed") / SPLIT_FILES[split])
    counts = json.loads(Path("data/processed/token_counts.json").read_text(encoding="utf-8"))
    records, excluded = eligible_records(records_all, counts, int(settings["max_prompt_tokens"]))
    if args.limit:
        records = records[: args.limit]
    prediction_path = Path(paths["predictions"]) / f"{name}_{split}.jsonl"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating '{name}' on {split}: {len(records)} eligible records "
          f"({excluded} excluded as too long for the context)", flush=True)

    if args.metrics_only:
        if not prediction_path.is_file():
            print(f"ERROR: no predictions at {prediction_path}", file=sys.stderr)
            return 2
        rows = read_jsonl(prediction_path)
        meta_path = prediction_path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    else:
        rows = run_predictions(args, settings, records, root, prediction_path)
        meta = json.loads(prediction_path.with_suffix(".meta.json").read_text(encoding="utf-8"))

    result = metrics_on_subsets(records, rows, meta, settings, root, Path(settings["leak_free_list"]))
    result.update({"name": name, "split": split, "adapter": args.adapter, "records_total": len(records_all),
                   "records_excluded_too_long": excluded, "config": settings})
    metrics_path = Path(paths["metrics"]) / f"{name}_{split}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    headline = result["all"]
    print(f"\n{name} on {split} (n={headline['n']})")
    print(f"  scene accuracy      : {headline['scene_classification']['accuracy']:.4f}")
    print(f"  scene macro-F1      : {headline['scene_classification']['macro_f1']:.4f}")
    print(f"  invalid outputs     : {headline['scene_classification']['invalid_predictions']}")
    print(f"  JSON parse rate     : {headline['structured_output']['json_parse_rate']:.4f}")
    print(f"  schema valid rate   : {headline['structured_output']['schema_valid_rate']:.4f}")
    for flag in ("fire", "smoke"):
        m = headline[f"{flag}_flag"]
        print(f"  {flag:<5} recall {m['recall']:.4f}  FPR {m['false_positive_rate']:.4f}  "
              f"precision {m['precision']:.4f}")
    loc = headline["localization"]["0.5"]
    print(f"  boxes @IoU0.5  fire P {loc['fire']['precision']:.4f} R {loc['fire']['recall']:.4f}  "
          f"smoke P {loc['smoke']['precision']:.4f} R {loc['smoke']['recall']:.4f}")
    print(f"  median latency      : {headline['efficiency']['latency_seconds']['median']} s")
    if "leak_free" in result:
        print(f"  leak-free subset n={result['leak_free']['n']}: "
              f"accuracy {result['leak_free']['scene_classification']['accuracy']:.4f}, "
              f"macro-F1 {result['leak_free']['scene_classification']['macro_f1']:.4f}")
    print(f"\nMetrics saved to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
