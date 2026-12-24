"""Measure single-image latency of the vision+language LoRA model.

    python scripts/measure_latency_probe.py

The full evaluation of the vision+language run used batched generation, so it
carries no per-image timing. This probe times a fixed random sample of test
images one at a time with the same settings as the main evaluation
(max_new_tokens 512, greedy decoding, warmup images discarded) and writes
outputs/reports/visionlora_latency_probe.json. Nothing is overwritten in
outputs/predictions or outputs/metrics.

Run with the Python environment that has Unsloth installed.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402

from forfire.data.conversations import extract_answer  # noqa: E402
from forfire.inference.predictor import load_predictor, predict  # noqa: E402

OUT = Path("outputs/reports/visionlora_latency_probe.json")


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def main() -> int:
    parser = argparse.ArgumentParser(description="Single-image latency probe for an adapter.")
    parser.add_argument("--adapter", default="outputs/adapters/full_e1_visionlora")
    parser.add_argument("--model-config", default="configs/train_qwen3vl_2b.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--eval-config", default="configs/evaluation.yaml")
    parser.add_argument("--images", type=int, default=40)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    import torch
    import warnings as _warnings
    _warnings.filterwarnings("ignore", "Kwargs passed to")

    settings = yaml.safe_load(Path(args.eval_config).read_text(encoding="utf-8"))["evaluation"]
    model_config = yaml.safe_load(Path(args.model_config).read_text(encoding="utf-8"))
    data_config = yaml.safe_load(Path(args.data_config).read_text(encoding="utf-8"))
    root = Path(data_config["dataset"]["root"]).resolve()

    records = [json.loads(l) for l in Path("data/processed/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = json.loads(Path("data/processed/token_counts.json").read_text(encoding="utf-8"))
    eligible = [r for r in records if counts.get(r["image"], {}).get("prompt_tokens", 0) <= int(settings["max_prompt_tokens"])]
    rng = random.Random(args.seed)
    sample = rng.sample(eligible, min(args.images, len(eligible)))
    print(f"eligible test records: {len(eligible)}; timing {len(sample)} sampled one at a time", flush=True)

    model, processor = load_predictor(model_config["model"], args.adapter)
    for record in sample[: int(settings["warmup_images"])]:
        predict(model, processor, record, root, max_new_tokens=16)
    torch.cuda.reset_peak_memory_stats()

    rows = []
    started = time.time()
    for index, record in enumerate(sample, start=1):
        row = predict(model, processor, record, root, max_new_tokens=int(settings["max_new_tokens"]))
        truth = extract_answer(record)
        row["truth_scene"] = truth["scene_label"]
        row["correct_scene"] = bool(row["schema_valid"] and row["answer"]["scene_label"] == truth["scene_label"])
        rows.append(row)
        if index % 10 == 0 or index == len(sample):
            print(f"  {index}/{len(sample)}  {time.time() - started:.0f}s", flush=True)

    peak = {
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
    }
    seconds = [r["seconds"] for r in rows]
    tps = [r["new_tokens"] / r["seconds"] for r in rows if r["seconds"] > 0]
    adapter_dir = Path(args.adapter)
    size = round(sum(p.stat().st_size for p in adapter_dir.rglob("*") if p.is_file()) / 1e6, 2) if adapter_dir.is_dir() else None
    result = {
        "adapter": args.adapter,
        "protocol": "one image at a time, greedy decoding, max_new_tokens 512",
        "images": len(rows),
        "seed": args.seed,
        "warmup_images": int(settings["warmup_images"]),
        "latency_seconds": {
            "mean": round(statistics.mean(seconds), 3),
            "median": round(statistics.median(seconds), 3),
            "p95": round(percentile(seconds, 0.95), 3),
            "max": round(max(seconds), 3),
        },
        "new_tokens": {
            "median": statistics.median(r["new_tokens"] for r in rows),
            "mean": round(statistics.mean(r["new_tokens"] for r in rows), 1),
            "max": max(r["new_tokens"] for r in rows),
        },
        "generation_tokens_per_second": {"median": round(statistics.median(tps), 2)},
        "schema_valid_rate": round(sum(r["schema_valid"] for r in rows) / len(rows), 4),
        "scene_accuracy_on_sample": round(sum(r["correct_scene"] for r in rows) / len(rows), 4),
        "adapter_size_mb": size,
        "gpu_memory": peak,
        "seconds_per_image": [r["seconds"] for r in rows],
        "note": "Small fixed sample for latency only; not a replacement for the full test-set metrics.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("images", "latency_seconds", "new_tokens", "generation_tokens_per_second", "gpu_memory")}, indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
