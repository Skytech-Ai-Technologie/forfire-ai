"""Fix D: audit training wall-clock times across every run.

    python scripts/analyze_training_time.py

Reads outputs/experiments.json and each run's log_history.json and compares
the measured runtime, steps, seconds per example and logged loss of every
training run, including the repeat timing run of the language-only model
(full_e1_native_r8_retime) if it exists. The purpose is to test whether the
5.5x shorter wall-clock of the vision+language run is reproducible.

Writes outputs/reports/training_time_audit.json. No GPU, no network.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("outputs/reports/training_time_audit.json")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main() -> int:
    experiments = load(Path("outputs/experiments.json")) or []
    rows: list[dict] = []
    for entry in experiments:
        run_id = entry.get("run_id")
        if not run_id:
            continue
        result = entry.get("result") or {}
        if not result.get("seconds"):
            continue
        history = load(Path("outputs/runs") / run_id / "log_history.json") or []
        last = history[-1] if history else {}
        steps = result.get("optimizer_steps") or last.get("step")
        seconds = float(result["seconds"])
        loss = result.get("loss") or {}
        rows.append({
            "run_id": run_id,
            "vision_lora": bool((entry.get("lora") or {}).get("finetune_vision_layers")),
            "seed": (entry.get("training") or {}).get("seed"),
            "image_resize": (entry.get("training") or {}).get("image_resize"),
            "split_source": (entry.get("dataset") or {}).get("split_source"),
            "steps": steps,
            "examples_seen": result.get("examples_seen"),
            "seconds": seconds,
            "minutes": round(seconds / 60, 1),
            "seconds_per_step": round(seconds / steps, 3) if steps else None,
            "seconds_per_example": result.get("seconds_per_example"),
            "total_flos": last.get("total_flos"),
            "train_loss_epoch": last.get("train_loss"),
            "first_logged_loss": loss.get("first_logged_loss"),
            "median_second_half_loss": loss.get("median_second_half_loss"),
            "last_logged_loss": loss.get("last_logged_loss"),
            "peak_allocated_gb": (result.get("gpu_memory") or {}).get("peak_allocated_gb"),
        })
    by_id = {r["run_id"]: r for r in rows}
    native = by_id.get("full_e1_native_r8")
    vision = by_id.get("full_e1_visionlora")
    retime = by_id.get("full_e1_native_r8_retime")
    ratios = {}
    if native and vision:
        ratios["vision_over_native_seconds"] = round(vision["seconds"] / native["seconds"], 3)
    if native and retime:
        ratios["retime_over_native_seconds"] = round(retime["seconds"] / native["seconds"], 3)
    if vision and retime:
        ratios["vision_over_retime_seconds"] = round(vision["seconds"] / retime["seconds"], 3)
    for other in ("full_e1_visionlora_seed2", "full_e1_visionlora_seed3"):
        if other in by_id and vision:
            ratios[f"{other}_over_vision_seconds"] = round(by_id[other]["seconds"] / vision["seconds"], 3)

    result = {"runs": rows, "ratios": ratios,
              "note": "all runs train one epoch on the same event-aware training split unless split_source is directories; "
                      "total_flos and train_loss_epoch come from the last log_history entry"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{'run_id':<32}{'vis':>4}{'seed':>6}{'steps':>6}{'min':>7}{'s/step':>8}{'FLOPs':>10}{'peakGB':>8}")
    for r in rows:
        flos = f"{r['total_flos']:.2e}" if r["total_flos"] else "n/a"
        peak = f"{r['peak_allocated_gb']:.2f}" if r["peak_allocated_gb"] else "n/a"
        print(f"{r['run_id']:<32}{'yes' if r['vision_lora'] else 'no':>4}{str(r['seed']):>6}{str(r['steps']):>6}"
              f"{r['minutes']:>7.1f}{r['seconds_per_step']:>8.2f}{flos:>10}{peak:>8}")
    for key, value in ratios.items():
        print(f"{key}: {value}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
